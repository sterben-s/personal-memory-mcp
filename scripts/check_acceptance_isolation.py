"""Fail-closed preflight for a disposable client acceptance profile.

This command only reads the supplied sandbox files. It never starts a client,
opens the formal memory repository, changes configuration, or writes a report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any, Iterable


DEFAULT_CLIENTS = ("antigravity", "claude-code", "codex")
_CLIENT_CONFIGS = {
    "antigravity": Path(".gemini/config/plugins/personal-memory/mcp_config.json"),
    "claude-code": Path(".claude.json"),
    "codex": Path(".codex/config.toml"),
    "claude-desktop": Path("AppData/Roaming/Claude/claude_desktop_config.json"),
}
_SOURCE_KEYS = (
    "antigravity_dir",
    "claude_code_dir",
    "claude_cowork_dir",
    "codex_dir",
)


def _expanded_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser()


def _input_path(value: str | Path, *, base: Path) -> Path:
    path = _expanded_path(value)
    return path if path.is_absolute() else base / path


def _absolute(value: str | Path, *, base: Path) -> Path:
    return _input_path(value, base=base).resolve(strict=False)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _overlaps(left: Path, right: Path) -> bool:
    return _inside(left, right) or _inside(right, left)


def _configured_path(value: Any, *, base: Path, label: str, errors: list[str]) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        _error(errors, f"{label} 缺失")
        return None
    expanded = _expanded_path(value)
    if not expanded.is_absolute():
        _error(errors, f"{label} 必须使用绝对路径")
        return None
    return expanded.resolve(strict=False)


def _formal_paths() -> tuple[Path, ...]:
    home = Path.home().resolve(strict=False)
    local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local").resolve(strict=False)
    return (
        home / "ai-memory",
        home / ".claude.json",
        home / ".claude",
        home / ".codex",
        home / ".gemini",
        local / "Claude-3p",
    )


def _read_structured(path: Path) -> dict[str, Any]:
    if path.suffix.casefold() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open("rb") as stream:
            value = tomllib.load(stream)
    if not isinstance(value, dict):
        raise ValueError("配置根节点不是对象")
    return value


def _error(errors: list[str], message: str) -> None:
    errors.append(message)


def _client_service(raw: dict[str, Any], client: str, errors: list[str]) -> dict[str, Any] | None:
    table_name = "mcp_servers" if client == "codex" else "mcpServers"
    servers = raw.get(table_name)
    if not isinstance(servers, dict):
        _error(errors, f"{client} 缺少 {table_name}")
        return None
    service = servers.get("personal-memory")
    if not isinstance(service, dict):
        _error(errors, f"{client} 缺少 personal-memory 服务节点")
        return None
    command = service.get("command")
    if not isinstance(command, str) or not command.strip():
        _error(errors, f"{client} 缺少 personal-memory command")
    args = service.get("args")
    if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
        _error(errors, f"{client} 的 personal-memory args 无效")
    else:
        for item in args:
            if item == "--repo" or item == "--config" or item.startswith("--repo=") or item.startswith("--config="):
                _error(errors, f"{client} 的 personal-memory args 含路径覆盖")
    env = service.get("env")
    if not isinstance(env, dict):
        _error(errors, f"{client} 缺少 personal-memory env")
        return None
    return env


def check_isolation(
    sandbox_root: str | Path,
    config_path: str | Path,
    memory_repo: str | Path,
    clients: Iterable[str] = DEFAULT_CLIENTS,
) -> dict[str, Any]:
    """Check that every acceptance input is contained by one disposable root."""
    cwd = Path.cwd().resolve(strict=False)
    root_input = _input_path(sandbox_root, base=cwd)
    config_input = _input_path(config_path, base=cwd)
    repo_input = _input_path(memory_repo, base=cwd)
    root = root_input.resolve(strict=False)
    config = config_input.resolve(strict=False)
    repo = repo_input.resolve(strict=False)
    selected = [str(client).strip().casefold() for client in clients if str(client).strip()]
    errors: list[str] = []
    seen: set[str] = set()

    def report() -> dict[str, Any]:
        return {
            "passed": not errors,
            "errors": errors,
            "sandbox_root": root.as_posix(),
            "config": config.as_posix(),
            "memory_repo": repo.as_posix(),
            "clients": selected,
        }

    if not selected:
        _error(errors, "必须至少指定一个隔离客户端")

    if not root.is_dir():
        _error(errors, "sandbox root 不存在或不是目录")
    if _inside(Path.home().resolve(strict=False), root):
        _error(errors, "sandbox root 不能包含当前用户目录")
    if any(_overlaps(root, formal) for formal in _formal_paths()):
        _error(errors, "sandbox root 不能与正式记忆或客户端目录重叠")
    if root_input.exists() and root_input.resolve(strict=False) != root_input:
        _error(errors, "sandbox root 不能是符号链接或目录联接")
    config_linked = config != config_input
    config_outside = not _inside(config, root)
    if config_linked:
        _error(errors, "配置文件不能是符号链接或目录联接")
    if config_outside:
        _error(errors, "配置文件必须位于 sandbox 内")
    if config_linked or config_outside:
        return report()
    if repo_input.exists() and repo_input.resolve(strict=False) != repo_input:
        _error(errors, "记忆仓不能是符号链接或目录联接")
    if config.suffix.casefold() != ".toml":
        _error(errors, "sandbox 配置文件必须使用 .toml")
    if not _inside(repo, root):
        _error(errors, "记忆仓必须位于 sandbox 内")
    config_exists = config.is_file()
    if not config_exists:
        _error(errors, "sandbox 配置文件不存在")
    if not repo.is_dir():
        _error(errors, "sandbox 记忆仓不存在或不是目录")

    raw: dict[str, Any] = {}
    if config_exists and config.suffix.casefold() == ".toml":
        try:
            raw = _read_structured(config)
        except (OSError, ValueError, TypeError, tomllib.TOMLDecodeError, json.JSONDecodeError):
            _error(errors, "sandbox 配置文件无法读取")

    for section in ("paths", "harvest", "embedding", "dream", "publish"):
        if section in raw and not isinstance(raw[section], dict):
            _error(errors, f"{section} 配置必须是 TOML 表")

    paths = raw.get("paths") if isinstance(raw.get("paths"), dict) else {}
    configured_repo = _configured_path(
        paths.get("memory_repo"), base=config.parent, label="paths.memory_repo", errors=errors,
    )
    if configured_repo is not None and configured_repo != repo:
        _error(errors, "sandbox 配置中的 memory_repo 与验收记忆仓不一致")

    for section in ("dream", "publish"):
        values = raw.get(section) if isinstance(raw.get(section), dict) else {}
        if "enabled" in values and values["enabled"] is not False:
            _error(errors, f"隔离验收不得启用 {section}")

    embedding = raw.get("embedding") if isinstance(raw.get("embedding"), dict) else {}
    if "enabled" in embedding and embedding["enabled"] is not False and embedding["enabled"] is not True:
        _error(errors, "embedding.enabled 必须是明确的布尔值")
    if embedding.get("enabled") is True:
        if embedding.get("provider", "local") != "local":
            _error(errors, "隔离验收只允许本地向量后端")
        cache_dir = _configured_path(
            embedding.get("cache_dir"), base=config.parent, label="embedding.cache_dir", errors=errors,
        )
        if cache_dir is not None and not _inside(cache_dir, root):
            _error(errors, "向量缓存必须位于 sandbox 内")

    harvest = raw.get("harvest") if isinstance(raw.get("harvest"), dict) else {}
    if "enabled" in harvest and type(harvest["enabled"]) is not bool:
        _error(errors, "harvest.enabled 必须是明确的布尔值")
    harvest_enabled = harvest.get("enabled") is True
    sources = harvest.get("sources") if isinstance(harvest.get("sources"), dict) else {}
    if harvest_enabled:
        for key in _SOURCE_KEYS:
            source = _configured_path(
                sources.get(key), base=config.parent, label=f"收割来源 {key}", errors=errors,
            )
            if source is None:
                continue
            if not _inside(source, root):
                _error(errors, f"收割来源 {key} 必须位于 sandbox 内")
            elif not source.is_dir():
                _error(errors, f"收割来源 {key} 不存在或不是目录")

    for client in selected:
        if client in seen:
            _error(errors, f"客户端重复指定 {client}")
            continue
        seen.add(client)
        relative = _CLIENT_CONFIGS.get(client)
        if relative is None:
            _error(errors, f"未知客户端 {client}")
            continue
        target_input = root / relative
        target = target_input.resolve(strict=False)
        linked = target != target_input
        outside = not _inside(target, root)
        if linked:
            _error(errors, f"{client} 配置不能是符号链接或目录联接")
        if outside:
            _error(errors, f"{client} 配置必须位于 sandbox 内")
        if linked or outside:
            continue
        if not target.is_file():
            _error(errors, f"{client} 沙箱配置不存在")
            continue
        try:
            client_raw = _read_structured(target)
        except (OSError, ValueError, TypeError, tomllib.TOMLDecodeError, json.JSONDecodeError):
            _error(errors, f"{client} 沙箱配置无法读取")
            continue
        env = _client_service(client_raw, client, errors)
        if env is None:
            continue
        client_config = _configured_path(
            env.get("PERSONAL_MEMORY_CONFIG"), base=target.parent,
            label=f"{client} PERSONAL_MEMORY_CONFIG", errors=errors,
        )
        client_repo = _configured_path(
            env.get("PERSONAL_MEMORY_REPO"), base=target.parent,
            label=f"{client} PERSONAL_MEMORY_REPO", errors=errors,
        )
        if client_config is not None and client_config != config:
            _error(errors, f"{client} 的 PERSONAL_MEMORY_CONFIG 未指向 sandbox 配置")
        if client_repo is not None and client_repo != repo:
            _error(errors, f"{client} 的 PERSONAL_MEMORY_REPO 未指向 sandbox 记忆仓")
        for label, value in (("PERSONAL_MEMORY_CONFIG", client_config), ("PERSONAL_MEMORY_REPO", client_repo)):
            if value is not None and not _inside(value, root):
                _error(errors, f"{client} 的 {label} 指向 sandbox 外")

    return report()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--memory-repo", type=Path, required=True)
    parser.add_argument("--clients", default=",".join(DEFAULT_CLIENTS))
    args = parser.parse_args()
    clients = tuple(part.strip() for part in args.clients.split(","))
    report = check_isolation(args.sandbox_root, args.config, args.memory_repo, clients)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
