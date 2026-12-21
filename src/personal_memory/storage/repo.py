"""记忆数据仓库结构管理、扫描、原子写入与冷热层迁移。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import uuid
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator

from personal_memory.config import AppConfig
from personal_memory.models import (
    CHINA_TZ, PROJECT_SLUG_PREFIX_LEN, MemoryDocument, normalize_project_name, now_iso, validate_valid_until,
)
from personal_memory.storage.git_ops import ensure_git_repo, git_commit_all
from personal_memory.storage.markdown_io import (
    atomic_write_bytes,
    atomic_write_text,
    make_summary,
    normalize_lf,
    parse_markdown_file,
    serialize_document,
    sha256_text,
    slugify_filename,
)


AGENT_PROTOCOL_CONTENT = """# Personal Memory Protocol
本地跨端记忆 MCP `personal-memory`。
1. 简单任务、已有充分依据时不查。无快照且缺背景时用 `memory_bootstrap(cwd=当前目录)`。已有快照不重复加载核心。
2. 缺历史依据用 `memory_search`。问到近期工作进展或安排、同事或客户约定、个人偏好或习惯时，主动先用 `memory_search`，可筛选已同步的微信工作交接（`project="wechat-work"`）或个人沟通（`project="wechat-personal"`）。涉及选择时把下一步要判断的事写入 `next_step`，不预设答案。摘要不全、依据冲突或需要原话时再用 `memory_read` 核对。旧事没找到可用 `memory_deep_recall`。
3. 经当次授权用 `memory_write` 保存重要决定或经验。要替换旧决定先核对再用 `memory_correct`。临时改口限当次。待整理记录仅作线索。
4. 以当次要求为准。进度和验收看项目 `CURRENT.md` 与工作树。历史记忆不授予操作权限。
5. 核心变更只进 `proposals/`，由本人在本机工作台审批。闲聊和一次性查询不入库。
"""

GITATTRIBUTES_CONTENT = """* text=auto eol=lf
*.md text eol=lf
*.toml text eol=lf
*.json text eol=lf
"""

GITIGNORE_CONTENT = """# 派生索引与运行日志（随时可删可重建）
.index/
logs/
*.lock
*.tmp
"""

SEED_CORE_FILES: dict[str, tuple[str, str]] = {
    "profile.md": (
        "个人画像与工作背景",
        """在此填写愿意跨会话共享的背景。保留能帮助助手理解任务的信息。

- 角色与常见任务：
- 熟悉的领域、工具和工作语言：
- 希望助手了解的长期目标：
""",
    ),
    "preferences.md": (
        "沟通风格与协作偏好",
        """在此填写已经确认的协作偏好，并注明适用场景。

- 回复语言、语气和详略：
- 常用交付格式及反馈方式：
- 需要先对齐的事项：
""",
    ),
    "decision_style.md": (
        "个人决策模型与协作期待",
        """在此填写做取舍时关注的因素。可用简短示例说明判断依据。

- 时间、成本、质量和风险的取舍顺序：
- 验证新方案所需的证据：
- 可以自主推进和需要确认的决策：
""",
    ),
    "rules.md": (
        "跨端通用红线与安全边界",
        """在此填写长期适用的权限和隐私边界。

- 需要明确授权的操作，例如发布、外发和付费调用：
- 应排除的会话、文件或信息类型：
- 对事实核查、验证和结果汇报的要求：

请将密码、API 密钥和令牌保存在独立凭据管理器中。记忆内容仅供参考，操作权限以当前会话为准。
""",
    ),
}


def generate_memory_id(prefix: str = "mem") -> str:
    """生成全局唯一的记忆 ID：mem_YYYYMMDD_xxxxxx。"""
    day = datetime.now(CHINA_TZ).strftime("%Y%m%d")
    return f"{prefix}_{day}_{uuid.uuid4().hex[:6]}"


def to_rel_posix(repo_root: Path, path: Path) -> str:
    """将绝对路径转为相对数据仓库的正斜杠路径。"""
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def infer_bucket(rel_path: str) -> str | None:
    """根据相对路径判定所属存储桶；非索引区返回 None。"""
    parts = rel_path.split("/")
    if not parts:
        return None
    top = parts[0].lower()
    if top == "core":
        return "core"
    if top == "projects":
        return "projects"
    if top in ("episodic", "daily", "archive"):
        return top
    if top == "inbox":
        # 仅索引 inbox/pending/，跳过 inbox/processed/
        if len(parts) >= 2 and parts[1].lower() == "pending":
            return "inbox"
        return None
    return None


def iter_markdown_stats(
    directory: Path, *, recursive: bool = True, reject_links: bool = False,
) -> Iterator[tuple[Path, os.stat_result]]:
    """复用目录扫描携带的文件元数据，绝不跟随符号链接或目录联接。"""
    if directory.resolve() != directory:
        if reject_links:
            raise ValueError("记忆目录不可指向链接。")
        return
    try:
        with os.scandir(directory) as scan:
            for entry in scan:
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    if reject_links and (entry.is_dir() or entry.name.lower().endswith(".md")):
                        raise ValueError("记忆目录或 Markdown 不可指向链接。")
                    continue
                if stat.S_ISDIR(info.st_mode) and recursive:
                    yield from iter_markdown_stats(Path(entry.path), reject_links=reject_links)
                elif stat.S_ISREG(info.st_mode) and (entry.name.lower() if os.name == "nt" else entry.name).endswith(".md"):
                    yield Path(entry.path), info
    except (FileNotFoundError, NotADirectoryError):
        return


def iter_indexable_stats(repo_root: Path) -> Iterator[tuple[Path, str, str, os.stat_result]]:
    """遍历可索引文件并同时返回扫描所得的元数据。"""
    root = repo_root.resolve()
    for top in ("core", "projects", "episodic", "daily", "inbox/pending", "archive"):
        bucket = top.split("/", 1)[0]
        for path, info in sorted(iter_markdown_stats(root / top, reject_links=True)):
            if not path.name.startswith("."):
                yield path, path.relative_to(root).as_posix(), bucket, info


def iter_indexable_files(repo_root: Path) -> Iterator[tuple[Path, str, str]]:
    """遍历数据仓库中全部应纳入索引的 Markdown 文件。"""
    for path, rel_path, bucket, _ in iter_indexable_stats(repo_root):
        yield path, rel_path, bucket


def init_memory_repo(cfg: AppConfig, init_git: bool = True) -> dict[str, object]:
    """初始化独立记忆数据仓库目录、种子文档、配置与 Git 初始快照。"""
    repo = cfg.memory_repo
    subdirs = [
        repo / "core",
        repo / "projects",
        repo / "episodic",
        repo / "daily",
        repo / "inbox" / "pending",
        repo / "inbox" / "backfill",
        repo / "inbox" / "processed",
        repo / "archive",
        repo / "proposals",
        repo / "protocols",
        repo / "logs",
        repo / ".index",
    ]
    for d in subdirs:
        d.mkdir(parents=True, exist_ok=True)

    created_files: list[str] = []

    def _ensure_file(path: Path, content: str) -> None:
        if not path.exists():
            atomic_write_text(path, content)
            created_files.append(to_rel_posix(repo, path))

    _ensure_file(repo / ".gitattributes", GITATTRIBUTES_CONTENT)
    _ensure_file(repo / ".gitignore", GITIGNORE_CONTENT)
    _ensure_file(repo / "protocols" / "AGENT_PROTOCOL.md", AGENT_PROTOCOL_CONTENT)

    config_toml_path = repo / "config.toml"
    if not config_toml_path.exists():
        repo_posix = repo.resolve().as_posix()
        ws_posix = cfg.workspace_root.resolve().as_posix()
        key_file_posix = cfg.dream.api_key_file.as_posix()
        config_text = f"""[paths]
memory_repo = "{repo_posix}"
workspace_root = "{ws_posix}"

[search]
default_top_k = {cfg.search.default_top_k}
bootstrap_max_tokens = {cfg.search.bootstrap_max_tokens}
search_max_tokens = {cfg.search.search_max_tokens}
snippet_max_chars = {cfg.search.snippet_max_chars}

[dream]
enabled = {str(cfg.dream.enabled).lower()}
provider = "{cfg.dream.provider}"
base_url = "{cfg.dream.base_url}"
model = "{cfg.dream.model}"
api_key_env = "{cfg.dream.api_key_env}"
api_key_file = "{key_file_posix}"
backfill_days_per_run = {cfg.dream.backfill_days_per_run}
max_tokens_per_run = {cfg.dream.max_tokens_per_run}
timeout_seconds = {cfg.dream.timeout_seconds}

[decay]
alpha = {cfg.decay.alpha}
lambda_rate = {cfg.decay.lambda_rate}
archive_threshold = {cfg.decay.archive_threshold}
grace_days = {cfg.decay.grace_days}

[harvest]
enabled = {str(cfg.harvest.enabled).lower()}
min_user_turns = {cfg.harvest.min_user_turns}
min_chars = {cfg.harvest.min_chars}
redact_secrets = true
exclude_path_patterns = []

[harvest.sources]
antigravity_dir = "{cfg.harvest.antigravity_dir.as_posix()}"
claude_code_dir = "{cfg.harvest.claude_code_dir.as_posix()}"
claude_cowork_dir = "{cfg.harvest.claude_cowork_dir.as_posix()}"
codex_dir = "{cfg.harvest.codex_dir.as_posix()}"
"""
        atomic_write_text(config_toml_path, config_text)
        created_files.append("config.toml")

    ts = now_iso()
    for fname, (title, body) in SEED_CORE_FILES.items():
        target = repo / "core" / fname
        if not target.exists():
            doc = MemoryDocument(
                id=f"core_{fname.removesuffix('.md')}",
                rel_path=f"core/{fname}",
                bucket="core",
                title=title,
                body=body.strip(),
                tier="hot",
                status="active",
                pinned=True,
                salience=1.0,
                project="",
                source_agent="manual",
                tags=["core"],
                created_at=ts,
                updated_at=ts,
            )
            atomic_write_text(target, serialize_document(doc))
            created_files.append(f"core/{fname}")

    git_inited = False
    commit_sha: str | None = None
    if init_git:
        git_inited = ensure_git_repo(repo)
        commit_sha = git_commit_all(repo, "init: initialize personal ai-memory repository")

    return {
        "memory_repo": repo.resolve().as_posix(),
        "created_files": created_files,
        "git_initialized": git_inited,
        "initial_commit": commit_sha,
    }


def write_inbox_note(
    repo_root: Path,
    title: str,
    content: str,
    salience: float = 0.6,
    tags: list[str] | None = None,
    project: str = "",
    source_agent: str = "unknown",
    kind: str = "explicit_note",
    session_id: str = "",
    *,
    valid_until: str = "",
    related_ids: list[str] | None = None,
) -> tuple[MemoryDocument, Path]:
    """无锁原子写入独立 UUID 碎片到 inbox/pending/。"""
    now = datetime.now(CHINA_TZ)
    ts_slug = now.strftime("%Y%m%d-%H%M%S")
    agent_slug = slugify_filename(source_agent or "agent", max_len=16)
    uid = uuid.uuid4().hex[:8]
    # 固定类型前缀，来源名即使是 harvest 或 harvest-client 也不会被识别为自动原片。
    category = {"harvest_chunk": "harvest-", "explicit_note": "note-"}.get(kind, "")
    filename = f"{ts_slug}-{category}{agent_slug}-{uid}.md"
    target = repo_root / "inbox" / "pending" / filename
    rel_path = f"inbox/pending/{filename}"
    ts = now.replace(microsecond=0).isoformat()

    extra: dict[str, object] = {"kind": kind}
    if session_id:
        extra["session_id"] = session_id

    doc_id = f"inb_{now:%Y%m%d}_{uid}"
    doc = MemoryDocument(
        id=doc_id,
        rel_path=rel_path,
        bucket="inbox",
        title=title.strip() or "未命名碎片",
        body=normalize_lf(content).strip(),
        tier="warm",
        status="active",
        pinned=False,
        salience=max(0.1, min(1.0, float(salience))),
        project=project.strip(),
        source_agent=source_agent.strip() or "unknown",
        tags=list(tags or []),
        created_at=ts,
        updated_at=ts,
        extra_meta=extra,
        valid_until=valid_until,
        related_ids=list(dict.fromkeys(ref for ref in related_ids or [] if ref != doc_id)),
    )
    atomic_write_text(target, serialize_document(doc))
    return doc, target


def write_episodic_note(
    repo_root: Path,
    title: str,
    content: str,
    salience: float = 0.7,
    tags: list[str] | None = None,
    project: str = "",
    source_agent: str = "unknown",
    supersedes: list[str] | None = None,
    *,
    valid_until: str = "",
    related_ids: list[str] | None = None,
) -> tuple[MemoryDocument, Path]:
    """写入一条结构化情景记忆到 episodic/。"""
    doc, path, _ = write_episodic_note_with_bytes(
        repo_root, title, content, salience, tags, project, source_agent, supersedes, valid_until=valid_until,
        related_ids=related_ids,
    )
    return doc, path


def write_episodic_note_with_bytes(
    repo_root: Path,
    title: str,
    content: str,
    salience: float = 0.7,
    tags: list[str] | None = None,
    project: str = "",
    source_agent: str = "unknown",
    supersedes: list[str] | None = None,
    *,
    timestamp: str | None = None,
    updated_at: str | None = None,
    extra_meta: dict[str, Any] | None = None,
    valid_until: str = "",
    related_ids: list[str] | None = None,
) -> tuple[MemoryDocument, Path, bytes]:
    """写入情景记忆，并返回实际交给原子写的字节。"""
    now = datetime.now(CHINA_TZ)
    ts = timestamp or now.replace(microsecond=0).isoformat()
    day_prefix = ts[:10]
    slug = slugify_filename(title, max_len=40)
    uid = uuid.uuid4().hex[:6]
    filename = f"{day_prefix}-{slug}-{uid}.md"
    target = repo_root / "episodic" / filename
    rel_path = f"episodic/{filename}"

    doc_id = f"mem_{day_prefix.replace('-', '')}_{uid}"
    doc = MemoryDocument(
        id=doc_id,
        rel_path=rel_path,
        bucket="episodic",
        title=title.strip() or "未命名记忆",
        body=normalize_lf(content).strip(),
        tier="warm",
        status="active",
        pinned=False,
        salience=max(0.1, min(1.0, float(salience))),
        project=project.strip(),
        source_agent=source_agent.strip() or "unknown",
        tags=list(tags or []),
        supersedes=list(supersedes or []),
        created_at=ts,
        updated_at=updated_at or ts,
        extra_meta=dict(extra_meta or {}),
        valid_until=valid_until,
        related_ids=list(dict.fromkeys(ref for ref in related_ids or [] if ref != doc_id)),
    )
    return doc, target, atomic_write_text(target, serialize_document(doc))


def _record_sources(doc: MemoryDocument, content: str, ids: list[str] | None) -> None:
    """同一文档可多次追加。按写入片段的摘要指纹保留各批来源，不把旧来源归给新段。"""
    if not ids:
        return
    evidence = doc.extra_meta.setdefault("source_refs", {})
    key = sha256_text(content)
    if not isinstance(evidence, dict) or not isinstance(evidence.get(key, []), list):
        raise ValueError("现有文档的来源索引需要人工核对。")
    evidence[key] = list(dict.fromkeys([*evidence.get(key, []), *ids]))


def upsert_daily_digest_with_bytes(
    repo_root: Path, day_str: str, project: str, summary: str, source_agent: str = "dream",
    *, source_ids: list[str] | None = None, wechat_context: bool = False,
) -> tuple[MemoryDocument, Path, bytes]:
    """按发生日及项目合并日志，调用方负责串行化同日写入。"""
    from personal_memory.harvest.redactor import redact_text

    day = date.fromisoformat(day_str)
    if day.isoformat() != day_str:
        raise ValueError("日志日期必须使用 YYYY-MM-DD。")
    label = " ".join(redact_text(project)[0].split()) or "通用工作"
    content = normalize_lf(redact_text(summary)[0]).strip()
    if not content:
        raise ValueError("日志摘要不得为空。")
    # 摘要自己的标题降一级，避免在下次合并时被解析成项目小节。
    content = re.sub(r"(?m)^ {0,3}#{1,2}[ \t]+", "### ", content)
    agent = " ".join(redact_text(source_agent)[0].split()) or "dream"
    rel_path = f"daily/{day_str}.md"
    path = repo_root.resolve() / rel_path
    _check_managed_path(path)

    if path.is_file():
        doc, _ = parse_markdown_file(path, rel_path, "daily")
        if doc.extra_meta.get("frontmatter_error"):
            raise OSError("现有每日日志的元数据需要先修复。")
    else:
        midnight = datetime.combine(day, time.min, tzinfo=CHINA_TZ).isoformat()
        # 归档后若收到同日补录，新文件与冷层历史须有独立 ID。
        doc = MemoryDocument(
            id=f"daily_{day:%Y%m%d}_{uuid.uuid4().hex[:8]}", rel_path=rel_path,
            bucket="daily", title=f"{day_str} 每日日志", body="", salience=0.55,
            tags=["daily"], source_agent=agent, created_at=midnight, updated_at=midnight,
            extra_meta={"kind": "daily_digest"},
        )

    if wechat_context:
        # 同日混合日志后续即使追加普通项目，也不能重新进入周期证据。
        doc.extra_meta['wechat_context'] = True
    _record_sources(doc, label + "\n" + content, source_ids)
    preamble, *sections = re.split(r"(?m)^## ([^\n]+)(?:\n|$)", doc.body)
    for index in range(0, len(sections), 2):
        if sections[index] == label:
            previous = sections[index + 1].strip()
            if f"\n\n{content}\n\n" not in f"\n\n{previous}\n\n":
                sections[index + 1] = "\n\n".join(filter(None, (previous, content)))
            break
    else:
        sections.extend((label, content))
    doc.body = "\n\n".join(filter(None, (
        preamble.strip(),
        *(f"## {heading}\n\n{section.strip()}" for heading, section in zip(sections[::2], sections[1::2])),
    )))
    return doc, path, atomic_write_text(path, serialize_document(doc))


def upsert_project_note(
    repo_root: Path,
    project: str,
    title: str,
    content: str,
    salience: float = 0.8,
    tags: list[str] | None = None,
    source_agent: str = "unknown",
    *,
    valid_until: str | None = None,
    related_ids: list[str] | None = None,
) -> tuple[MemoryDocument, Path]:
    """新增或增量追加项目跨端背景卡（projects/<project-slug>.md）。"""
    doc, path, _ = upsert_project_note_with_bytes(
        repo_root, project, title, content, salience, tags, source_agent, valid_until=valid_until,
        related_ids=related_ids,
    )
    return doc, path


_PROJECT_STATUS_PREFIX = "> 当前现况："


def _project_status(content: str, title: str) -> str:
    """取首个可读摘要句，压缩为不超过 80 字的单行现况。"""
    summary = make_summary(content, max_chars=80) or " ".join(title.split()) or "暂无更新。"
    first = re.split(r"(?<=[。！？!?])\s*", summary, maxsplit=1)[0]
    return _PROJECT_STATUS_PREFIX + first[:80]


def _project_body_without_status(body: str) -> str:
    first, _, tail = body.partition("\n")
    return tail.lstrip("\n") if first.startswith(_PROJECT_STATUS_PREFIX) else body


def _project_card_slug(name: str) -> str:
    if len(name) <= PROJECT_SLUG_PREFIX_LEN:
        return slugify_filename(name, max_len=PROJECT_SLUG_PREFIX_LEN).lower()
    # 清理过的前缀仅供辨认。即使清理后变得很短，也用完整身份计算哈希，并避开短名文件范围。
    full = slugify_filename(name, max_len=None)
    prefix = full[:PROJECT_SLUG_PREFIX_LEN].lower().ljust(PROJECT_SLUG_PREFIX_LEN, "_")
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


class ProjectIdentityError(ValueError):
    """项目卡无法唯一定位，调用方可保留本批原件并继续处理其他项目。"""


@dataclass(frozen=True, slots=True)
class _ProjectTarget:
    rel_path: str
    source: MemoryDocument | None = None
    digest: str = ""

    @property
    def archive_path(self) -> str | None:
        return self.source.rel_path if self.source and self.source.bucket == "archive" else None


def _check_identity_conflict(root: Path, doc_id: str, buckets: tuple[str, ...]) -> None:
    """按 Markdown 原件核对另一层；按 ID 去重的派生索引无法证明唯一性。"""
    for bucket in buckets:
        for path, _ in iter_markdown_stats(root / bucket, reject_links=True):
            try:
                other, _ = parse_markdown_file(path, path.relative_to(root).as_posix(), bucket)
            except FileNotFoundError:
                continue
            if other.id == doc_id:
                raise ProjectIdentityError("冷热两层存在同 ID 原件冲突，已保留双方，请人工核对。")


def _find_project(root: Path, expected_id: str, name: str = "") -> _ProjectTarget | None:
    """仅在预期路径缺失时扫描原件。索引按 ID 去重，不能用于判断是否有多个原件。"""
    match = None
    names = {name, _project_card_slug(name)} if name and len(name) <= PROJECT_SLUG_PREFIX_LEN else {name}
    for bucket in ("projects", "archive"):
        for path, _ in iter_markdown_stats(root / bucket, reject_links=True):
            rel = path.relative_to(root).as_posix()
            doc, digest = parse_markdown_file(path, rel, bucket)
            if doc.id != expected_id and not (name and doc.project in names):
                continue
            if bucket == "archive":
                try:
                    is_project = _archive_bucket(doc) == "projects"
                    if is_project:
                        rel = _archive_destination(doc)
                        _check_managed_path(root / rel)
                except ValueError as exc:
                    raise ProjectIdentityError("项目卡归档来源路径无效，无法安全续写。") from exc
                if not is_project:
                    if doc.id == expected_id:
                        raise ProjectIdentityError("项目卡 ID 与其他归档原件冲突。")
                    continue
                if (root / rel).exists():
                    raise ProjectIdentityError("项目卡恢复路径已被占用，已保留双方原件。")
            if match is not None or doc.extra_meta.get("frontmatter_error"):
                raise ProjectIdentityError("项目卡原件重复或损坏，无法安全续写。")
            match = _ProjectTarget(rel, doc, digest)
    return match


def project_note_rel_path(repo_root: Path, project: str, title: str = "") -> str:
    """只读定位项目卡，含合并别名和归档卡的恢复位置。"""
    return _resolve_project_note(repo_root, project, title).rel_path


def _resolve_project_note(repo_root: Path, project: str, title: str = "") -> _ProjectTarget:
    root = repo_root.resolve()
    name = normalize_project_name(project or title)
    slug = _project_card_slug(name)
    rel = f"projects/{slug}.md"
    previous = None
    visited: set[str] = set()
    while rel not in visited:
        visited.add(rel)
        path = root / rel
        _check_managed_path(path)
        if path.is_file():
            doc, digest = parse_markdown_file(path, rel, "projects")
            _check_identity_conflict(root, doc.id, ("archive",))
            resolved = _ProjectTarget(rel, doc, digest)
        else:
            expected_id = previous.extra_meta["superseded_by"] if previous else f"proj_{slug}"
            resolved = _find_project(root, expected_id, "" if previous else name)
            if resolved is None:
                if previous is not None:
                    raise ProjectIdentityError("项目分身的主卡已失踪，无法安全续写。")
                return _ProjectTarget(rel)
            doc = resolved.source
            visited.add(resolved.rel_path)
        broken_meta = doc.extra_meta.get("frontmatter_error")
        if previous is None:
            if (max(len(name), len(doc.project)) > PROJECT_SLUG_PREFIX_LEN
                    and (doc.project != name or broken_meta)):
                # 首卡仍须与请求的长项目完全一致，不能仅凭文件名或哈希认领。
                raise ProjectIdentityError("项目卡原件归属与指定项目不符。")
        else:
            if doc.id != previous.extra_meta["superseded_by"] or broken_meta:
                raise ProjectIdentityError("项目分身的主卡指针与原件不符。")
            # 合并允许主卡归属不同。跨长项目时，每一跳还需目标卡确认合并关系。
            if (max(len(name), len(previous.project), len(doc.project)) > PROJECT_SLUG_PREFIX_LEN
                    and doc.project != previous.project and previous.id not in doc.supersedes
                    and not any(isinstance(aliases, list) and previous.project in aliases for aliases in (
                        doc.extra_meta.get("aliases"), doc.extra_meta.get("weekly_merged_projects"),
                        doc.extra_meta.get("monthly_merged_projects"),
                    ))):
                raise ProjectIdentityError("项目分身的主卡未确认该项目归属的合并关系。")
        if broken_meta:
            raise ProjectIdentityError("项目卡原件元数据需要先修复。")
        target = doc.extra_meta.get("superseded_by_path", doc.extra_meta.get("merged_into_path"))
        expected_id = doc.extra_meta.get("superseded_by")
        if doc.status != "superseded" or (target is None and expected_id is None):
            return resolved
        if target is None and isinstance(expected_id, str) and expected_id.startswith("proj_"):
            target = f"projects/{expected_id[5:]}.md"
        if (not isinstance(expected_id, str) or not expected_id or not isinstance(target, str)
                or not target.startswith("projects/") or not target.endswith(".md")
                or any(part in ("", ".", "..") for part in target.split("/")) or re.search(r"[\\\\:]", target)):
            raise ProjectIdentityError("项目分身的主卡指针无效。")
        previous, rel = doc, target
    raise ProjectIdentityError("项目分身的主卡指针存在循环。")


def upsert_project_note_with_bytes(
    repo_root: Path,
    project: str,
    title: str,
    content: str,
    salience: float = 0.8,
    tags: list[str] | None = None,
    source_agent: str = "unknown",
    *,
    timestamp: str | None = None,
    historical_at: str | None = None,
    valid_until: str | None = None,
    related_ids: list[str] | None = None,
) -> tuple[MemoryDocument, Path, bytes]:
    """更新项目背景卡；已有卡片的回溯更新只追加历史，不修改元数据。"""
    resolved = _resolve_project_note(repo_root, project, title)
    return _write_project_update(repo_root, resolved, project, title, content, salience, tags, source_agent,
                                 timestamp=timestamp, historical_at=historical_at, valid_until=valid_until,
                                 related_ids=related_ids)


def _write_project_update(
    repo_root: Path, resolved: _ProjectTarget, project: str, title: str, content: str,
    salience: float, tags: list[str] | None, source_agent: str, *, timestamp: str | None,
    historical_at: str | None, valid_until: str | None = None, related_ids: list[str] | None = None,
    source_ids: list[str] | None = None,
) -> tuple[MemoryDocument, Path, bytes]:
    """对已核验的位置写一次最终正文，避免先唤醒再追加留下中间版本。"""
    rel_path = resolved.rel_path
    target = repo_root / rel_path
    proj_slug = target.stem
    ts = timestamp or now_iso()
    content = normalize_lf(content).strip()
    status = _project_status(content, title)

    def save(card: MemoryDocument) -> tuple[MemoryDocument, Path, bytes]:
        _record_sources(card, content, source_ids)
        if resolved.archive_path:
            written = _move_from_archive(repo_root.resolve(), resolved.archive_path, resolved.digest, card)
        else:
            if resolved.source is None and target.exists():
                raise ProjectIdentityError("项目卡写入路径已被占用。")
            if resolved.source and sha256_text(target.read_text(encoding="utf-8-sig")) != resolved.digest:
                raise ProjectIdentityError("项目卡原件在写入前已变化。")
            written = atomic_write_text(target, serialize_document(card))
        return card, target, written

    if resolved.source is not None:
        existing = resolved.source
        if resolved.archive_path:
            existing = _revived_document(existing, rel_path, ts)
        historical = historical_at is not None
        heading = "历史补录" if historical else "更新"
        occurred_at = historical_at or ts
        addition = f"## {heading}（{occurred_at[:16].replace('T', ' ')} · {source_agent or 'unknown'}）— {title.strip()}\n\n{content}"
        if historical:
            existing.body = f"{existing.body.rstrip()}\n\n{addition}".strip()
            return save(existing)
        history = _project_body_without_status(existing.body).strip()
        existing.body = "\n\n".join(part for part in (status, history, addition) if part)
        existing.updated_at = ts
        existing.salience = max(existing.salience, max(0.1, min(1.0, float(salience))))
        existing.tags = sorted(set(existing.tags) | set(tags or []))
        if related_ids:
            existing.related_ids = list(dict.fromkeys(ref for ref in [*existing.related_ids, *related_ids] if ref != existing.id))
        existing.status = "active"
        if valid_until is not None:
            existing.valid_until = valid_until
        if existing.tier == "cold":
            existing.tier = "warm"
        return save(existing)

    name = normalize_project_name(project or title)
    doc = MemoryDocument(
        id=f"proj_{proj_slug}",
        rel_path=rel_path,
        bucket="projects",
        title=title.strip() or proj_slug,
        body="\n\n".join(part for part in (status, content) if part),
        tier="warm",
        status="active",
        pinned=False,
        salience=max(0.1, min(1.0, float(salience))),
        # 哈希是文件定位符，不替换批次与检索使用的长项目归属。
        project=name if len(name) > PROJECT_SLUG_PREFIX_LEN else proj_slug,
        source_agent=source_agent.strip() or "unknown",
        tags=sorted(set(tags or []) | {"project"}),
        valid_until=valid_until or "",
        related_ids=list(dict.fromkeys(ref for ref in related_ids or [] if ref != f"proj_{proj_slug}")),
        created_at=historical_at or ts,
        updated_at=historical_at or ts,
    )
    return save(doc)


def append_core_proposal(
    repo_root: Path,
    title: str,
    content: str,
    source_agent: str = "unknown",
    tags: list[str] | None = None,
    target_file: str = "preferences.md",
    reason: str = "",
    *,
    valid_until: str = "",
    mode: str = "append",
    related_ids: list[str] | None = None,
) -> Path:
    """将核心层变更转为待人工审批提案。"""
    path, _ = append_core_proposal_with_bytes(
        repo_root, title, content, source_agent, tags, target_file, reason, valid_until=valid_until, mode=mode,
        related_ids=related_ids,
    )
    return path


_PROPOSAL_MODES = {"append": "追加", "rewrite": "整篇精简替换"}


def append_core_proposal_with_bytes(
    repo_root: Path,
    title: str,
    content: str,
    source_agent: str = "unknown",
    tags: list[str] | None = None,
    target_file: str = "preferences.md",
    reason: str = "",
    *,
    now: datetime | None = None,
    valid_until: str = "",
    mode: str = "append",
    source_body_hash: str = "",
    related_ids: list[str] | None = None,
) -> tuple[Path, bytes]:
    """追加待审批提案，并返回实际交给原子写的字节。"""
    if mode not in _PROPOSAL_MODES:
        raise ValueError("合并模式仅接受 append 或 rewrite。")
    if source_body_hash and (mode != "rewrite" or not re.fullmatch(r"[0-9a-f]{64}", source_body_hash)):
        raise ValueError("原正文指纹无效。")
    source_version = f"- **原正文指纹**：{source_body_hash}\n" if source_body_hash else ""
    deadline = f"- **建议有效期**：{validate_valid_until(valid_until)}\n" if valid_until else ""
    links = f"- **关联记忆 ID**：{json.dumps(related_ids, ensure_ascii=False)}\n" if related_ids else ""
    if target_file not in SEED_CORE_FILES:
        raise ValueError("目标文件不在核心文件白名单中。")
    now = now or datetime.now(CHINA_TZ)
    day_str = now.strftime("%Y-%m-%d")
    proposal_path = repo_root / "proposals" / f"{day_str}-core-proposal.md"
    ts = now.replace(microsecond=0).isoformat()
    _check_managed_path(repo_root.resolve() / "proposals" / proposal_path.name)
    tags_str = " ".join(", ".join(tags or []).split()) or "无"
    source = " ".join(source_agent.split()) or "unknown"
    try:
        old_text = normalize_lf(proposal_path.read_text(encoding="utf-8-sig")).rstrip()
    except FileNotFoundError:
        old_text = ""
    while True:
        proposal_id = f"prop_{now:%Y%m%d}_{uuid.uuid4().hex[:6]}"
        if f"`{proposal_id}`" not in old_text:
            break
    # 建议内容中的同名标题不能被识别为另一份审批记录。
    suggestion = re.sub(r"(?m)^## 提案：", r"\\## 提案：", normalize_lf(content).strip())
    section = (
        f"## 提案：{' '.join(title.split()) or '未命名核心记忆变更'}\n\n"
        f"- **提出时间**：{ts}\n"
        f"- **来源客户端**：{source}\n"
        f"- **标签**：{tags_str}\n"
        f"- **审批状态**：`pending`\n"
        f"- **提案 ID**：`{proposal_id}`\n"
        f"- **目标文件**：`{target_file}`\n"
        f"- **合并模式**：{_PROPOSAL_MODES[mode]}\n{source_version}"
        f"- **原因**：{' '.join(reason.split())}\n{deadline}{links}\n"
        f"### 建议内容\n\n{suggestion}\n"
    )

    if old_text:
        new_text = f"{old_text}\n\n---\n\n{section}"
    else:
        header = (
            f"# 核心记忆变更提案（{day_str}）\n\n"
            "> 本文件由防污染闸门自动生成。确认无误后请手工合并到 `core/profile.md`、"
            "`core/preferences.md`、`core/decision_style.md` 或 `core/rules.md`。\n\n"
            "---\n\n"
        )
        new_text = header + section

    return proposal_path, atomic_write_text(proposal_path, new_text)


_PROPOSAL_HEADING = re.compile(r"^## 提案：([^\n]+)\n", re.MULTILINE)
_PROPOSAL_CONTENT = re.compile(r"^### 建议内容[ \t]*\n", re.MULTILINE)
_PROPOSAL_STATE = re.compile(r"^- \*\*审批状态\*\*：`(pending|approved|rejected)`", re.MULTILINE)
_LEGACY_TARGET = re.compile(r"^\*\*目标文件\*\*[：:]\s*`([^`\n]+)`\s*\n")
_LEGACY_REASON = re.compile(r"^\*\*提出理由\*\*[：:]\s*(.+?)(?:\n\n|\Z)", re.DOTALL)


def _check_managed_path(path: Path) -> None:
    """拒绝通过文件或目录链接访问受管理的路径。"""
    if path.resolve() != path:
        raise ValueError("数据仓路径不可指向链接。")


def _proposal_entries(repo_root: Path) -> Iterator[tuple[dict[str, Any], str, tuple[int, int]]]:
    """解析结构化提案和旧提案，保留审批状态在原文中的位置。"""
    root = repo_root.resolve()
    directory = root / "proposals"
    _check_managed_path(directory)
    for path in sorted(directory.glob("*.md")):
        if path.is_symlink():
            continue
        try:
            text = normalize_lf(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            continue
        rel_path = path.relative_to(root).as_posix()
        headings = list(_PROPOSAL_HEADING.finditer(text))
        for ordinal, heading in enumerate(headings):
            end = headings[ordinal + 1].start() if ordinal + 1 < len(headings) else len(text)
            section = text[heading.end():end]
            body_marker = _PROPOSAL_CONTENT.search(section)
            if not body_marker:
                continue
            metadata = section[:body_marker.start()]
            state = _PROPOSAL_STATE.search(metadata)
            if not state:
                continue
            fields = dict(re.findall(r"^- \*\*([^\n*]+)\*\*：[ \t]*(.*)$", metadata, re.MULTILINE))
            suggestion = section[body_marker.end():].strip()
            if end < len(text) and suggestion.endswith("\n\n---"):
                suggestion = suggestion[:-5].rstrip()
            proposal_id = fields.get("提案 ID", "").strip().strip("`")
            target_file = fields.get("目标文件", "").strip().strip("`")
            reason = fields.get("原因", "").strip()
            if not proposal_id:
                key = f"{rel_path}:{ordinal}".encode("utf-8")
                proposal_id = f"prop_legacy_{hashlib.sha256(key).hexdigest()[:16]}"
                legacy_target = _LEGACY_TARGET.match(suggestion)
                if legacy_target and not target_file:
                    target_file = legacy_target[1].removeprefix("core/")
                    suggestion = suggestion[legacy_target.end():].lstrip()
                    legacy_reason = _LEGACY_REASON.match(suggestion)
                    if legacy_reason:
                        reason = legacy_reason[1].strip()
                        suggestion = suggestion[legacy_reason.end():].lstrip()
            suggestion = re.sub(r"(?m)^\\## 提案：", "## 提案：", suggestion)
            plain_mode = re.search(r"(?m)^- 合并模式[：:]\s*([^\n]+)", metadata)
            mode_label = fields.get("合并模式", plain_mode[1] if plain_mode else "").strip().strip("`")
            entry = {
                "proposal_id": proposal_id, "rel_path": rel_path, "target_file": target_file or "preferences.md",
                "mode": "rewrite" if mode_label in ("rewrite", _PROPOSAL_MODES["rewrite"]) else "append",
                "title": heading[1].strip(), "reason": reason, "suggested_markdown": suggestion,
                "created_at": fields.get("提出时间", "").strip(), "status": state[1],
                "source_agent": fields.get("来源客户端", "").strip().strip("`") or "unknown",
            }
            if raw_links := fields.get("关联记忆 ID"):
                try:
                    refs = json.loads(raw_links)
                except ValueError:
                    refs = None
                if isinstance(refs, list):
                    entry["related_ids"] = [ref for ref in refs if isinstance(ref, str)]
            if deadline := fields.get("建议有效期"):
                entry["valid_until"] = deadline
            if source_body_hash := fields.get("原正文指纹"):
                entry["source_body_hash"] = source_body_hash.strip()
            yield entry, text, (heading.end() + state.start(1), heading.end() + state.end(1))


def list_pending_proposals(repo_root: Path) -> list[dict[str, Any]]:
    """列出已脱敏的待审提案，保留提案 ID 和路径供审批定位。"""
    from personal_memory.harvest.redactor import redact_text

    pending = []
    for entry, _, _ in _proposal_entries(repo_root):
        if entry["status"] == "pending":
            for field in ("title", "reason", "suggested_markdown", "source_agent"):
                entry[field] = redact_text(entry[field])[0]
            pending.append(entry)
    return pending


list_core_proposals = list_pending_proposals


class StaleCoreProposalError(ValueError):
    """原正文已变化，整篇替换须基于当前正文重新生成。"""


def resolve_core_proposal(
    repo_root: Path, proposal_id: str, action: str, edited_content: str = "",
    *, written_paths: list[str] | None = None, written_blobs: dict[str, bytes | None] | None = None,
) -> dict[str, Any]:
    """执行人工审批，按需记录实际写入的路径；调用方负责串行化。"""
    if action not in ("approve", "reject"):
        raise ValueError("审批动作仅接受 approve 或 reject。")
    matches = [(entry, text, span) for entry, text, span in _proposal_entries(repo_root)
               if entry["proposal_id"] == proposal_id]
    if not matches:
        raise FileNotFoundError("未找到指定提案。")
    if len(matches) != 1:
        raise ValueError("提案 ID 重复，无法安全审批。")
    entry, text, (start, end) = matches[0]
    if entry["status"] != "pending":
        raise ValueError("该提案已处理。")

    root = repo_root.resolve()
    proposal_path = root / entry["rel_path"]
    _check_managed_path(proposal_path)
    target_path = None
    mode = entry["mode"]
    core_written = None
    if action == "approve":
        from personal_memory.harvest.redactor import redact_text

        target_file = entry["target_file"]
        if target_file not in SEED_CORE_FILES:
            raise ValueError("目标文件不在核心文件白名单中。")
        selected = normalize_lf(edited_content or entry["suggested_markdown"])
        content = redact_text(selected)[0].strip()
        if not content:
            raise ValueError("审批内容不得为空。")
        target_path = f"core/{target_file}"
        target = root / target_path
        _check_managed_path(target)
        core_before = target.read_bytes() if target.exists() else None
        if core_before is not None:
            doc, _ = parse_markdown_file(target, target_path, "core")
            if doc.extra_meta.get("frontmatter_error"):
                raise ValueError("请先修复核心文件的 Frontmatter。")
        elif mode == "rewrite":
            raise StaleCoreProposalError("核心档案已不存在，无法整篇替换。")
        else:
            doc = MemoryDocument(
                f"core_{target.stem}", target_path, "core", SEED_CORE_FILES[target_file][0], "",
                tier="hot", pinned=True, salience=1.0,
            )
        new_body = None
        if mode == "rewrite":
            source_hash = entry.get("source_body_hash")
            if source_hash and source_hash != sha256_text(doc.body.strip()):
                raise StaleCoreProposalError("核心档案正文已变化，请拒绝旧提案并重新生成。")
            new_body = content
        else:
            lines = content.splitlines()
            # 已是列表的建议可直接附加；否则将其整理成单个条目。
            item = content if re.match(r"^[-*+]\s", lines[0]) else "- " + "\n".join(
                [lines[0], *(f"  {line}" if line else "" for line in lines[1:])]
            )
            if f"\n\n{item}\n\n" not in f"\n\n{doc.body.rstrip()}\n\n":
                new_body = "\n\n".join(part for part in (doc.body.rstrip(), item) if part)
        if (target.read_bytes() if target.exists() else None) != core_before:
            raise StaleCoreProposalError("核心档案在审批期间已变化，请重新载入。")
        links = list(dict.fromkeys(ref for ref in [*doc.related_ids, *entry.get("related_ids", [])] if ref != doc.id))
        if new_body is not None or links != doc.related_ids:
            if new_body is not None:
                doc.body = new_body
            doc.related_ids = links
            doc.updated_at = now_iso()
            core_written = atomic_write_text(target, serialize_document(doc))

    status = "approved" if action == "approve" else "rejected"
    try:
        written = atomic_write_text(proposal_path, text[:start] + status + text[end:])
    except OSError:
        if core_written is not None and target.is_file() and target.read_bytes() == core_written:
            if core_before is None:
                target.unlink()
            else:
                atomic_write_bytes(target, core_before)
        raise
    if core_written is not None:
        if written_paths is not None:
            written_paths.append(target_path)
        if written_blobs is not None:
            written_blobs[target_path] = core_written
    if written_paths is not None:
        written_paths.append(entry["rel_path"])
    if written_blobs is not None:
        written_blobs[entry["rel_path"]] = written
    return {
        "status": status, "proposal_id": proposal_id, "proposal_path": entry["rel_path"],
        "target_path": target_path, "mode": mode,
        "message": {"approved": "提案已批准并替换核心正文。" if mode == "rewrite" else "提案已批准并合入。",
                    "rejected": "提案已拒绝。"}[status],
    }


def _archive_bucket(doc: MemoryDocument) -> str:
    bucket = doc.extra_meta.get("archived_from_bucket")
    origin = doc.extra_meta.get("archived_from_path")
    if bucket is None and isinstance(origin, str):
        bucket = origin.partition("/")[0]
    if bucket is not None:
        if bucket not in ("projects", "daily", "episodic"):
            raise ValueError("归档来源目录无效。")
        return bucket
    folders = doc.rel_path.split("/")[1:-1]
    if doc.id.startswith("proj_") or "projects" in folders:
        return "projects"
    if doc.id.startswith("daily_") or doc.extra_meta.get("kind") == "daily_digest" or "daily" in folders:
        return "daily"
    return "episodic"


def _validate_card_path(rel: str, bucket: str) -> None:
    if (not isinstance(rel, str) or not rel.startswith(f"{bucket}/") or not rel.endswith(".md")
            or any(part in ("", ".", "..") for part in rel.split("/")) or re.search(r"[\\:\x00]", rel)):
        raise ValueError("记忆原件路径无效。")


def _archive_destination(doc: MemoryDocument) -> str:
    bucket = _archive_bucket(doc)
    rel = doc.extra_meta.get("archived_from_path")
    if rel is None:
        filename = Path(doc.rel_path).name
        if bucket == "daily":
            match = re.match(r"daily_([0-9]{8})(?:_|$)", doc.id)
            day = date.fromisoformat(match[1] if match else doc.created_at[:10])
            filename = f"{day}.md"
        elif bucket == "projects" and doc.id.startswith("proj_"):
            # 旧归档同名时可能在文件名末尾加过避让后缀。
            slug = doc.id.removeprefix("proj_")
            if slug and Path(slug).name == slug:
                filename = f"{slug}.md"
        rel = f"{bucket}/{filename}"
    _validate_card_path(rel, bucket)
    return rel


def _revived_document(doc: MemoryDocument, rel: str, timestamp: str) -> MemoryDocument:
    meta = doc.extra_meta.copy()
    meta.pop("archived_from_bucket", None)
    meta.pop("archived_from_path", None)
    return replace(doc, rel_path=rel, bucket=rel.partition("/")[0], tier="warm", status="active",
                   updated_at=timestamp, extra_meta=meta)


def _create_exclusive(target: Path, data: bytes) -> None:
    """同目录刷盘后独占发布完整文件，目标存在时不替换。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows 的 rename 拒绝已有目标；POSIX 的 rename 会覆盖，改用独占硬链接。
        if os.name == "nt":
            os.rename(temp, target)
        else:
            os.link(temp, target)
    except FileExistsError as exc:
        raise ProjectIdentityError("恢复路径已被占用，已保留双方原件。") from exc
    finally:
        temp.unlink(missing_ok=True)


def _move_from_archive(root: Path, old_rel: str, digest: str, revived: MemoryDocument) -> bytes:
    source = root / old_rel
    target = root / revived.rel_path
    _check_managed_path(source)
    _check_managed_path(target)
    _check_identity_conflict(root, revived.id, ("projects", "episodic", "daily"))
    written = serialize_document(revived).encode("utf-8")
    _create_exclusive(target, written)
    try:
        if sha256_text(source.read_text(encoding="utf-8-sig")) != digest:
            raise ProjectIdentityError("归档原件在恢复期间已变化。")
        source.unlink()
    except (OSError, ValueError):
        if target.is_file() and target.read_bytes() == written:
            target.unlink()
        raise
    return written


def reactivate_archived_doc(
    repo_root: Path, doc: MemoryDocument, *, written_blobs: dict[str, bytes | None] | None = None,
) -> tuple[MemoryDocument, Path, str]:
    """按归档来源恢复，旧卡按项目 ID、日志日期或原文件名恢复。"""
    root = repo_root.resolve()
    old_rel = doc.rel_path
    _validate_card_path(old_rel, "archive")
    _check_managed_path(root / old_rel)
    current, digest = parse_markdown_file(root / old_rel, old_rel, "archive")
    if current.id != doc.id or current.extra_meta.get("frontmatter_error"):
        raise ValueError("归档原件身份已变化或元数据损坏。")
    revived = _revived_document(current, _archive_destination(current), now_iso())
    written = _move_from_archive(root, old_rel, digest, revived)
    if written_blobs is not None:
        written_blobs.update({old_rel: None, revived.rel_path: written})
    return revived, root / revived.rel_path, old_rel
