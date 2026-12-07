"""配置加载与路径解析模块。"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_MEMORY_REPO = Path.home() / "ai-memory"
DEFAULT_WORKSPACE_ROOT = Path.home() / "projects"


@dataclass(slots=True)
class SearchConfig:
    """检索与上下文预算配置。"""

    default_top_k: int = 5
    bootstrap_max_tokens: int = 4000
    search_max_tokens: int = 2400
    snippet_max_chars: int = 240


@dataclass(slots=True)
class DreamConfig:
    """离线做梦模型配置（Phase 2 使用，不存明文密钥）。"""

    enabled: bool = False
    provider: str = "openai-compatible"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "local-model"
    api_key_env: str = "DEEPSEEK_API_KEY"
    api_key_file: Path = field(
        default_factory=lambda: Path.home() / ".config" / "personal-memory" / "dream-api-key"
    )
    max_tokens_per_run: int = 600_000
    backfill_days_per_run: int = 0
    timeout_seconds: int = 120


@dataclass(slots=True)
class DecayConfig:
    """记忆衰减与沉降参数配置。"""

    alpha: float = 0.25
    lambda_rate: float = 0.0231
    archive_threshold: float = 0.15
    grace_days: int = 14


def _default_claude_cowork_dir() -> Path:
    """定位 Claude-3p 的本地 Cowork 会话目录。"""
    local_app_data = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return local_app_data / "Claude-3p" / "local-agent-mode-sessions"


@dataclass(slots=True)
class HarvestConfig:
    """被动会话日志收割配置（Phase 2 使用）。"""

    enabled: bool = False
    min_user_turns: int = 2
    min_chars: int = 150
    redact_secrets: bool = True
    exclude_path_patterns: list[str] = field(default_factory=list)
    antigravity_dir: Path = field(
        default_factory=lambda: Path.home() / ".gemini" / "antigravity" / "brain"
    )
    claude_code_dir: Path = field(
        default_factory=lambda: Path.home() / ".claude" / "projects"
    )
    codex_dir: Path = field(
        default_factory=lambda: Path.home() / ".codex" / "sessions"
    )
    claude_cowork_dir: Path = field(default_factory=_default_claude_cowork_dir)


@dataclass(slots=True)
class PublishConfig:
    """将开场个人记忆快照自动同步到各端全局规则文件的配置（默认关闭以防单测污染本机）。"""

    enabled: bool = False
    antigravity_rule_file: Path | None = field(
        default_factory=lambda: Path.home()
        / ".gemini"
        / "config"
        / "plugins"
        / "personal-memory"
        / "rules"
        / "memory-snapshot.md"
    )
    claude_rule_file: Path | None = field(
        default_factory=lambda: Path.home() / ".claude" / "CLAUDE.md"
    )
    codex_rule_file: Path | None = field(
        default_factory=lambda: Path.home() / ".codex" / "AGENTS.md"
    )


@dataclass(slots=True)
class AppConfig:
    """个人记忆系统主配置对象。"""

    memory_repo: Path = field(default_factory=lambda: DEFAULT_MEMORY_REPO)
    workspace_root: Path = field(default_factory=lambda: DEFAULT_WORKSPACE_ROOT)
    search: SearchConfig = field(default_factory=SearchConfig)
    dream: DreamConfig = field(default_factory=DreamConfig)
    decay: DecayConfig = field(default_factory=DecayConfig)
    harvest: HarvestConfig = field(default_factory=HarvestConfig)
    publish: PublishConfig = field(default_factory=PublishConfig)

    @property
    def index_dir(self) -> Path:
        return self.memory_repo / ".index"

    @property
    def db_path(self) -> Path:
        return self.index_dir / "memory.db"

    @property
    def logs_dir(self) -> Path:
        return self.memory_repo / "logs"

    def resolve_dream_api_key(self) -> str | None:
        """按约定顺序读取做梦模型 API Key：环境变量优先，其次外置单文件。"""
        env_val = os.environ.get(self.dream.api_key_env, "").strip()
        if env_val:
            return env_val
        key_file = self.dream.api_key_file
        if key_file and key_file.is_file():
            text = key_file.read_text(encoding="utf-8").strip()
            if text:
                return text
        return None


def _as_path(raw: str | Path | None, fallback: Path) -> Path:
    if raw is None or str(raw).strip() == "":
        return fallback
    return Path(os.path.expandvars(str(raw))).expanduser()


def load_config(
    config_path: str | Path | None = None,
    memory_repo_override: str | Path | None = None,
) -> AppConfig:
    """加载配置：命令行覆盖 > 显式配置文件 > 环境变量 > 默认数据仓 config.toml > 内置默认值。"""
    resolved_cfg_path: Path | None = None
    if config_path:
        resolved_cfg_path = _as_path(config_path, Path())
    elif os.environ.get("PERSONAL_MEMORY_CONFIG"):
        resolved_cfg_path = _as_path(os.environ["PERSONAL_MEMORY_CONFIG"], Path())
    else:
        env_repo = os.environ.get("PERSONAL_MEMORY_REPO")
        base_repo = (
            _as_path(memory_repo_override, DEFAULT_MEMORY_REPO)
            if memory_repo_override
            else _as_path(env_repo, DEFAULT_MEMORY_REPO)
        )
        candidate = base_repo / "config.toml"
        if candidate.is_file():
            resolved_cfg_path = candidate

    raw: dict[str, Any] = {}
    if resolved_cfg_path and resolved_cfg_path.is_file():
        with resolved_cfg_path.open("rb") as f:
            raw = tomllib.load(f)

    paths_tbl = raw.get("paths", {})
    search_tbl = raw.get("search", {})
    dream_tbl = raw.get("dream", {})
    decay_tbl = raw.get("decay", {})
    harvest_tbl = raw.get("harvest", {})
    sources_tbl = harvest_tbl.get("sources", {})
    publish_tbl = raw.get("publish", {})

    env_repo = os.environ.get("PERSONAL_MEMORY_REPO")
    if memory_repo_override:
        memory_repo = _as_path(memory_repo_override, DEFAULT_MEMORY_REPO)
    elif env_repo:
        memory_repo = _as_path(env_repo, DEFAULT_MEMORY_REPO)
    else:
        memory_repo = _as_path(paths_tbl.get("memory_repo"), DEFAULT_MEMORY_REPO)

    workspace_root = _as_path(paths_tbl.get("workspace_root"), DEFAULT_WORKSPACE_ROOT)
    search_defaults = SearchConfig()
    dream_defaults = DreamConfig()
    publish_defaults = PublishConfig()

    def _opt_path(value: object, fallback: Path | None) -> Path | None:
        if value is None:
            return fallback
        if str(value).strip() == "":
            return None
        return _as_path(str(value), fallback or Path())

    cfg = AppConfig(
        memory_repo=memory_repo,
        workspace_root=workspace_root,
        search=SearchConfig(
            default_top_k=int(search_tbl.get("default_top_k", search_defaults.default_top_k)),
            bootstrap_max_tokens=int(search_tbl.get("bootstrap_max_tokens", search_defaults.bootstrap_max_tokens)),
            search_max_tokens=int(search_tbl.get("search_max_tokens", search_defaults.search_max_tokens)),
            snippet_max_chars=int(search_tbl.get("snippet_max_chars", search_defaults.snippet_max_chars)),
        ),
        dream=DreamConfig(
            enabled=bool(dream_tbl.get("enabled", dream_defaults.enabled)),
            provider=str(dream_tbl.get("provider", dream_defaults.provider)),
            base_url=str(dream_tbl.get("base_url", dream_defaults.base_url)),
            model=str(dream_tbl.get("model", dream_defaults.model)),
            api_key_env=str(dream_tbl.get("api_key_env", dream_defaults.api_key_env)),
            api_key_file=_as_path(dream_tbl.get("api_key_file"), dream_defaults.api_key_file),
            max_tokens_per_run=int(dream_tbl.get("max_tokens_per_run", dream_defaults.max_tokens_per_run)),
            backfill_days_per_run=int(dream_tbl.get("backfill_days_per_run", dream_defaults.backfill_days_per_run)),
            timeout_seconds=int(dream_tbl.get("timeout_seconds", dream_defaults.timeout_seconds)),
        ),
        decay=DecayConfig(
            alpha=float(decay_tbl.get("alpha", 0.25)),
            lambda_rate=float(decay_tbl.get("lambda_rate", 0.0231)),
            archive_threshold=float(decay_tbl.get("archive_threshold", 0.15)),
            grace_days=int(decay_tbl.get("grace_days", 14)),
        ),
        harvest=HarvestConfig(
            enabled=bool(harvest_tbl.get("enabled", False)),
            min_user_turns=int(harvest_tbl.get("min_user_turns", 2)),
            min_chars=int(harvest_tbl.get("min_chars", 150)),
            redact_secrets=bool(harvest_tbl.get("redact_secrets", True)),
            exclude_path_patterns=list(harvest_tbl.get("exclude_path_patterns", [])),
            antigravity_dir=_as_path(
                sources_tbl.get("antigravity_dir"),
                Path.home() / ".gemini" / "antigravity" / "brain",
            ),
            claude_code_dir=_as_path(
                sources_tbl.get("claude_code_dir"),
                Path.home() / ".claude" / "projects",
            ),
            claude_cowork_dir=_as_path(
                sources_tbl.get("claude_cowork_dir"), _default_claude_cowork_dir()
            ),
            codex_dir=_as_path(
                sources_tbl.get("codex_dir"),
                Path.home() / ".codex" / "sessions",
            ),
        ),
        publish=PublishConfig(
            enabled=bool(publish_tbl.get("enabled", publish_defaults.enabled)),
            antigravity_rule_file=_opt_path(
                publish_tbl.get("antigravity_rule_file"),
                publish_defaults.antigravity_rule_file,
            ),
            claude_rule_file=_opt_path(
                publish_tbl.get("claude_rule_file"),
                publish_defaults.claude_rule_file,
            ),
            codex_rule_file=_opt_path(
                publish_tbl.get("codex_rule_file"),
                publish_defaults.codex_rule_file,
            ),
        ),
    )
    return cfg
