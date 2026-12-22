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
class EmbeddingConfig:
    """可选的文档向量与混合检索配置。"""

    enabled: bool = False
    provider: str = "local"
    model: str = "BAAI/bge-small-zh-v1.5"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key_env: str = "EMBEDDING_API_KEY"
    api_key_file: Path = field(
        default_factory=lambda: Path.home() / ".config" / "personal-memory" / "embedding-api-key"
    )
    cache_dir: Path | None = None
    batch_size: int = 32
    timeout_seconds: int = 30
    rrf_k: int = 60
    vector_weight: float = 1.0
    min_score: float = 0.25
    max_chars: int = 1500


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
class WeChatHarvestConfig:
    """微信离线导出文件白名单收割配置（默认关闭）。"""

    enabled: bool = False
    export_dir: Path | None = None
    self_names: list[str] = field(default_factory=list)
    work_contacts: list[str] = field(default_factory=list)
    personal_contacts: list[str] = field(default_factory=list)
    work_project: str = "wechat-work"
    personal_project: str = "wechat-personal"
    contact_projects: dict[str, str] = field(default_factory=dict)


def validate_wechat_config(
    wcfg: WeChatHarvestConfig, *, known_projects: set[str] | None = None,
) -> list[dict[str, str]]:
    """只读校验白名单。诊断只含固定文案，项目存在性由调用方提供。"""
    work = {name.strip().casefold() for name in wcfg.work_contacts if name.strip()}
    personal = {name.strip().casefold() for name in wcfg.personal_contacts if name.strip()}
    reserved = {"", "wechat-work", "wechat-personal", wcfg.work_project.strip(), wcfg.personal_project.strip()}
    issues: list[dict[str, str]] = []

    def report(code: str, message: str) -> None:
        issues.append({"code": code, "severity": "error", "message": message})

    for _ in work & personal:
        report("duplicate_across_lists", "同一别名同时出现在工作和私人白名单。")
    targets_by_alias: dict[str, set[str]] = {}
    for alias, project in wcfg.contact_projects.items():
        key, target = alias.strip().casefold(), project.strip()
        targets_by_alias.setdefault(key, set()).add(target)
        if key in personal:
            report("personal_bound_to_project", "私人白名单联系人不能绑定业务项目。")
        elif key not in work:
            report("contact_project_not_whitelisted", "定向绑定的联系人须在工作白名单内。")
        if target in reserved:
            report("contact_project_reserved", "定向绑定的目标为空或为微信保留项目。")
        elif known_projects is not None and target not in known_projects:
            report("contact_project_unknown", "定向绑定的目标项目在当前记忆仓中不存在。")
    for targets in targets_by_alias.values():
        if len(targets) > 1:
            report("conflicting_contact_project", "同一归一化别名不能绑定到不同业务项目。")
    return issues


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
    wechat: WeChatHarvestConfig = field(default_factory=WeChatHarvestConfig)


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
    snapshot_mode: str = "full"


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
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)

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
        return _resolve_api_key(self.dream.api_key_env, self.dream.api_key_file)

    def resolve_embedding_api_key(self) -> str | None:
        """优先从环境变量读取向量服务密钥，其次读取外置文件。"""
        return _resolve_api_key(self.embedding.api_key_env, self.embedding.api_key_file)


def _resolve_api_key(env: str, key_file: Path) -> str | None:
    env_val = os.environ.get(env, "").strip()
    if env_val:
        return env_val
    if key_file and key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip() or None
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
    embedding_tbl = raw.get("embedding", {})
    dream_tbl = raw.get("dream", {})
    decay_tbl = raw.get("decay", {})
    harvest_tbl = raw.get("harvest", {})
    sources_tbl = harvest_tbl.get("sources", {})
    wechat_tbl = harvest_tbl.get("wechat", {})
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
    embedding_defaults = EmbeddingConfig()
    dream_defaults = DreamConfig()
    wechat_defaults = WeChatHarvestConfig()
    publish_defaults = PublishConfig()

    def _wechat_names(key: str) -> list[str]:
        values = wechat_tbl.get(key, [])
        if not isinstance(values, list):
            return []
        return [name.strip() for name in values if isinstance(name, str) and name.strip()]

    contact_projects = wechat_tbl.get("contact_projects", {})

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
        embedding=EmbeddingConfig(
            enabled=bool(embedding_tbl.get("enabled", embedding_defaults.enabled)),
            provider=str(embedding_tbl.get("provider", embedding_defaults.provider)),
            model=str(embedding_tbl.get("model", embedding_defaults.model)),
            base_url=str(embedding_tbl.get("base_url", embedding_defaults.base_url)),
            api_key_env=str(embedding_tbl.get("api_key_env", embedding_defaults.api_key_env)),
            api_key_file=_as_path(embedding_tbl.get("api_key_file"), embedding_defaults.api_key_file),
            cache_dir=_opt_path(embedding_tbl.get("cache_dir"), embedding_defaults.cache_dir),
            batch_size=int(embedding_tbl.get("batch_size", embedding_defaults.batch_size)),
            timeout_seconds=int(embedding_tbl.get("timeout_seconds", embedding_defaults.timeout_seconds)),
            rrf_k=int(embedding_tbl.get("rrf_k", embedding_defaults.rrf_k)),
            vector_weight=float(embedding_tbl.get("vector_weight", embedding_defaults.vector_weight)),
            min_score=float(embedding_tbl.get("min_score", embedding_defaults.min_score)),
            max_chars=int(embedding_tbl.get("max_chars", embedding_defaults.max_chars)),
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
            wechat=WeChatHarvestConfig(
                enabled=wechat_tbl.get("enabled") is True,
                export_dir=_opt_path(wechat_tbl.get("export_dir"), None),
                self_names=_wechat_names("self_names"),
                work_contacts=_wechat_names("work_contacts"),
                personal_contacts=_wechat_names("personal_contacts"),
                work_project=str(wechat_tbl.get("work_project", wechat_defaults.work_project)),
                personal_project=str(wechat_tbl.get("personal_project", wechat_defaults.personal_project)),
                contact_projects={name: project for name, project in contact_projects.items()
                                  if isinstance(project, str)} if isinstance(contact_projects, dict) else {},
            ),
        ),
        publish=PublishConfig(
            enabled=bool(publish_tbl.get("enabled", publish_defaults.enabled)),
            snapshot_mode=str(publish_tbl.get("snapshot_mode", publish_defaults.snapshot_mode)),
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
