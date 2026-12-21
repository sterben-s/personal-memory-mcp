"""验收前置检查必须拒绝任何指向正式环境的配置。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_acceptance_isolation as isolation  # noqa: E402
from check_acceptance_isolation import check_isolation  # noqa: E402


def _write_isolated_fixture(root: Path, *, repo_value: str | None = None,
                            source_value: str | None = None) -> tuple[Path, Path]:
    memory_repo = root / "memory"
    memory_repo.mkdir()
    source = root / "logs"
    source.mkdir()
    config = root / "config.toml"
    config.write_text(
        "[paths]\n"
        f"memory_repo = {json.dumps(repo_value or memory_repo.as_posix())}\n"
        "[harvest]\n"
        "enabled = true\n"
        "[harvest.sources]\n"
        f"claude_code_dir = {json.dumps(source_value or source.as_posix())}\n"
        f"codex_dir = {json.dumps(source_value or source.as_posix())}\n"
        f"antigravity_dir = {json.dumps(source_value or source.as_posix())}\n"
        f"claude_cowork_dir = {json.dumps(source_value or source.as_posix())}\n",
        encoding="utf-8",
        newline="\n",
    )

    claude = root / ".claude.json"
    claude.write_text(json.dumps({"mcpServers": {"personal-memory": {
        "command": sys.executable,
        "args": ["-m", "personal_memory.cli", "serve"],
        "env": {
            "PERSONAL_MEMORY_CONFIG": config.as_posix(),
            "PERSONAL_MEMORY_REPO": memory_repo.as_posix(),
        },
    }}}, ensure_ascii=False), encoding="utf-8")
    codex = root / ".codex" / "config.toml"
    codex.parent.mkdir()
    codex.write_text(
        "[mcp_servers.personal-memory]\n"
        f"command = {json.dumps(sys.executable)}\n"
        "args = [\"-m\", \"personal_memory.cli\", \"serve\"]\n"
        f"env = {{ PERSONAL_MEMORY_CONFIG = {json.dumps(config.as_posix())}, "
        f"PERSONAL_MEMORY_REPO = {json.dumps(memory_repo.as_posix())} }}\n",
        encoding="utf-8",
        newline="\n",
    )
    anti = root / ".gemini" / "config" / "plugins" / "personal-memory" / "mcp_config.json"
    anti.parent.mkdir(parents=True)
    anti.write_text(json.dumps({"mcpServers": {"personal-memory": {
        "command": sys.executable,
        "args": ["-m", "personal_memory.cli", "serve"],
        "env": {
            "PERSONAL_MEMORY_CONFIG": config.as_posix(),
            "PERSONAL_MEMORY_REPO": memory_repo.as_posix(),
        },
    }}}, ensure_ascii=False), encoding="utf-8")
    return config, memory_repo


def test_isolation_accepts_all_paths_inside_explicit_sandbox(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is True
    assert report["errors"] == []
    assert report["clients"] == ["antigravity", "claude-code", "codex"]


@pytest.mark.parametrize("field", ["repo", "source"])
def test_isolation_rejects_formal_path_outside_sandbox(tmp_path: Path, field: str) -> None:
    formal = tmp_path.parent / "formal-memory-do-not-use"
    config, memory_repo = _write_isolated_fixture(
        tmp_path,
        repo_value=formal.as_posix() if field == "repo" else None,
        source_value=formal.as_posix() if field == "source" else None,
    )

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("sandbox" in error.lower() for error in report["errors"])


def test_isolation_rejects_client_config_pointing_outside_sandbox(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    formal = tmp_path.parent / "formal-config-do-not-use.toml"
    payload = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    payload["mcpServers"]["personal-memory"]["env"]["PERSONAL_MEMORY_CONFIG"] = formal.as_posix()
    (tmp_path / ".claude.json").write_text(json.dumps(payload), encoding="utf-8")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("claude" in error.lower() for error in report["errors"])


@pytest.mark.parametrize("section", ["dream", "publish"])
def test_isolation_rejects_side_effecting_features(tmp_path: Path, section: str) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    with config.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(f"\n[{section}]\nenabled = true\n")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any(section in error.lower() for error in report["errors"])


@pytest.mark.parametrize("settings", [
    "[embedding]\nenabled = true\n",
    "[embedding]\nenabled = true\nprovider = \"remote\"\ncache_dir = \"{root}/cache\"\n",
    "[embedding]\nenabled = true\ncache_dir = \"{outside}\"\n",
])
def test_isolation_rejects_unsafe_embedding_settings(tmp_path: Path, settings: str) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    outside = tmp_path.parent / "formal-embedding-cache"
    with config.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("\n" + settings.format(root=tmp_path.as_posix(), outside=outside.as_posix()))

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("向量" in error or "embedding" in error.lower() for error in report["errors"])


@pytest.mark.parametrize("section", ["harvest", "dream", "publish", "embedding"])
def test_isolation_rejects_non_table_settings(tmp_path: Path, section: str) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    text = config.read_text(encoding="utf-8")
    if section == "harvest":
        text = text.split("[harvest]", 1)[0]
    config.write_text(f"{section} = true\n" + text, encoding="utf-8", newline="\n")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any(section in error.lower() for error in report["errors"])


def test_isolation_rejects_non_boolean_harvest_flag(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    text = config.read_text(encoding="utf-8").replace("enabled = true", 'enabled = "true"', 1)
    config.write_text(text, encoding="utf-8", newline="\n")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("harvest" in error.lower() for error in report["errors"])


def test_isolation_rejects_empty_client_selection(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)

    report = check_isolation(tmp_path, config, memory_repo, clients=())

    assert report["passed"] is False
    assert any("客户端" in error for error in report["errors"])


def test_isolation_expands_environment_paths_before_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    monkeypatch.setenv("PM_ACCEPTANCE_ROOT", str(tmp_path))
    text = config.read_text(encoding="utf-8")
    text = text.replace(memory_repo.as_posix(), "$PM_ACCEPTANCE_ROOT/memory")
    text = text.replace((tmp_path / "logs").as_posix(), "$PM_ACCEPTANCE_ROOT/logs")
    config.write_text(text, encoding="utf-8", newline="\n")
    for filename in (".claude.json", ".codex/config.toml", ".gemini/config/plugins/personal-memory/mcp_config.json"):
        path = tmp_path / filename
        text = path.read_text(encoding="utf-8")
        text = text.replace(config.as_posix(), "$PM_ACCEPTANCE_ROOT/config.toml")
        text = text.replace(memory_repo.as_posix(), "$PM_ACCEPTANCE_ROOT/memory")
        path.write_text(text, encoding="utf-8", newline="\n")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is True


def test_isolation_checks_only_the_personal_memory_server_entry(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    payload = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    server = payload["mcpServers"].pop("personal-memory")
    payload["mcpServers"]["unrelated"] = server
    (tmp_path / ".claude.json").write_text(json.dumps(payload), encoding="utf-8")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("personal-memory" in error for error in report["errors"])


def test_isolation_rejects_command_line_repo_or_config_overrides(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    payload = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    payload["mcpServers"]["personal-memory"]["args"] = ["--repo", "C:/formal-memory", "serve"]
    (tmp_path / ".claude.json").write_text(json.dumps(payload), encoding="utf-8")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("覆盖" in error or "args" in error for error in report["errors"])


def test_isolation_rejects_relative_runtime_paths(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    text = config.read_text(encoding="utf-8").replace(memory_repo.as_posix(), "memory")
    config.write_text(text, encoding="utf-8", newline="\n")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("绝对" in error for error in report["errors"])


def test_isolation_rejects_missing_harvest_source(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    missing = (tmp_path / "missing-logs").as_posix()
    text = config.read_text(encoding="utf-8").replace((tmp_path / "logs").as_posix(), missing, 1)
    config.write_text(text, encoding="utf-8", newline="\n")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("不存在" in error for error in report["errors"])


def test_isolation_accepts_claude_desktop_when_explicitly_selected(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    desktop = tmp_path / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json"
    desktop.parent.mkdir(parents=True)
    desktop.write_text((tmp_path / ".claude.json").read_text(encoding="utf-8"), encoding="utf-8")

    report = check_isolation(tmp_path, config, memory_repo, clients=("claude-desktop",))

    assert report["passed"] is True


@pytest.mark.parametrize("case", ["linked-inside", "linked-outside", "outside"])
def test_isolation_returns_without_reading_an_unsafe_main_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    config, memory_repo = _write_isolated_fixture(sandbox)
    target = (sandbox if case == "linked-inside" else tmp_path) / "redirected.toml"
    target.write_bytes(config.read_bytes())
    config_input = target if case == "outside" else config
    resolve = Path.resolve

    def resolve_redirect(path: Path, *args, **kwargs) -> Path:
        return target if path == config else resolve(path, *args, **kwargs)

    def reject_read(path: Path) -> dict:
        pytest.fail(f"应在解析任何配置前拒绝主配置，实际尝试读取 {path}")

    # 模拟符号链接或目录联接解析结果，避免受 Windows 创建链接权限影响。
    monkeypatch.setattr(Path, "resolve", resolve_redirect)
    monkeypatch.setattr(isolation, "_read_structured", reject_read)
    report = check_isolation(sandbox, config_input, memory_repo, clients=("claude-code",))

    assert report["passed"] is False
    if case != "outside":
        assert "配置文件不能是符号链接或目录联接" in report["errors"]
    if case != "linked-inside":
        assert "配置文件必须位于 sandbox 内" in report["errors"]


@pytest.mark.parametrize("outside_sandbox", [False, True])
def test_isolation_never_parses_a_redirected_client_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside_sandbox: bool,
) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    config, memory_repo = _write_isolated_fixture(sandbox)
    client_path = sandbox / ".claude.json"
    target = (tmp_path if outside_sandbox else sandbox) / "redirected.json"
    client_path.rename(target)
    resolve = Path.resolve
    read_structured = isolation._read_structured

    def resolve_redirect(path: Path, *args, **kwargs) -> Path:
        return target if path == client_path else resolve(path, *args, **kwargs)

    def read_config(path: Path) -> dict:
        assert path == config, f"不应解析客户端配置 {path}"
        return read_structured(path)

    # 模拟解析到链接目标，避免回归断言因 Windows 符号链接权限被跳过。
    monkeypatch.setattr(Path, "resolve", resolve_redirect)
    monkeypatch.setattr(isolation, "_read_structured", read_config)
    report = check_isolation(sandbox, config, memory_repo, clients=("claude-code",))

    assert report["passed"] is False
    assert any("链接" in error for error in report["errors"])
    if outside_sandbox:
        assert any("必须位于 sandbox 内" in error for error in report["errors"])


def test_isolation_rejects_linked_client_config(tmp_path: Path) -> None:
    config, memory_repo = _write_isolated_fixture(tmp_path)
    real = tmp_path / "real-claude.json"
    real.write_text((tmp_path / ".claude.json").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / ".claude.json").unlink()
    try:
        (tmp_path / ".claude.json").symlink_to(real)
    except OSError:
        pytest.skip("Windows 当前环境不允许创建文件符号链接")

    report = check_isolation(tmp_path, config, memory_repo)

    assert report["passed"] is False
    assert any("链接" in error for error in report["errors"])
