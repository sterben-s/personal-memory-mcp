"""将开场个人记忆快照同步发布到各客户端自动加载的全局规则文件。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.harvest.redactor import redact_text
from personal_memory.models import now_iso
from personal_memory.storage.markdown_io import atomic_write_text, normalize_lf

__all__ = [
    "BEGIN_MARKER",
    "END_MARKER",
    "publish_memory_snapshot",
    "render_memory_snapshot",
]

BEGIN_MARKER = "<!-- BEGIN PERSONAL_MEMORY_SNAPSHOT -->"
END_MARKER = "<!-- END PERSONAL_MEMORY_SNAPSHOT -->"
_BLOCK_RE = re.compile(
    re.escape(BEGIN_MARKER) + r"[\s\S]*?" + re.escape(END_MARKER),
)


def render_memory_snapshot(cfg: AppConfig) -> str:
    """复用开场摘要的有效期筛选，渲染面向新会话的 Markdown 快照。"""
    from personal_memory.mcp_server.tools import memory_bootstrap

    mode = cfg.publish.snapshot_mode
    if mode not in ("full", "core", "light"):
        raise ValueError("publish.snapshot_mode 仅支持 full、core、light。")
    if mode == "full":
        data = memory_bootstrap(cfg, cwd="", include_projects=True)
    else:
        data = _core_snapshot_data(cfg)
    return _format_snapshot(data, mode, now_iso()[:10])


def _core_snapshot_data(cfg: AppConfig) -> dict[str, Any]:
    """精简版只读稳定档案和提案数量，不同步索引、不搜索项目和近况。"""
    from personal_memory.index import count_pending_proposals
    from personal_memory.mcp_server import tools
    from personal_memory.models import is_expired
    from personal_memory.storage.markdown_io import parse_markdown_file
    from personal_memory.storage.repo import iter_markdown_stats

    root = cfg.memory_repo.resolve()
    rows = []
    for path, _ in sorted(iter_markdown_stats(root / "core", reject_links=True)):
        if path.name.startswith("."):
            continue
        rel = path.relative_to(root).as_posix()
        doc, _ = parse_markdown_file(path, rel, "core")
        if doc.extra_meta.get("frontmatter_error"):
            raise ValueError("核心档案元数据异常，未发布快照。")
        if doc.status != "active" or is_expired(doc.valid_until):
            continue
        rows.append({"id": doc.id, "title": doc.title, "rel_path": rel, "body": doc.body, "summary": ""})
    rows.sort(key=lambda r: tools._CORE_ORDER.get(r["rel_path"], len(tools._CORE_ORDER)))
    clipped = any(len(tools._safe_text(row["body"])) > tools.CORE_SUMMARY_MAX_CHARS for row in rows)
    data = {
        "core_summaries": [tools._summary(row, core=True) for row in rows],
        "pending_proposals_count": count_pending_proposals(root),
        "truncated_sections": ["core_summaries"] if clipped else [],
        "current_project": None, "recent_highlights": [], "active_projects": [], "recent_project_decisions": [],
    }
    tools._fit_bootstrap(data, cfg.search.bootstrap_max_tokens)
    return data


def _format_snapshot(data: dict[str, Any], mode: str, updated_day: str) -> str:
    """按整份档案决定是否常驻，沿用原有摘要，保留无法识别的自定义核心档案。"""
    lines: list[str] = [
        "# 个人长期记忆快照（自动同步）",
        "",
        (
            f"> 更新日期：{updated_day}。由 `personal-memory` 自动同步，开场已携带以下个人记忆，"
            "无需重复加载核心。首次涉及具体项目可用 `memory_bootstrap(project_only=True, cwd=当前目录)` 补齐项目决定。"
            "查昨日日志、项目细节或历史踩坑时用 `memory_search`，长文命中后用 "
            "`memory_read(id_or_path=命中ID, offset=match_offset)` 直达原文，按 `next_offset` 续读。"
            "具体项目实时进度以项目 `CURRENT.md` 为准，本快照不生成操作授权。"
        ),
    ]

    summaries = data.get("core_summaries", [])
    if mode != "full":
        rules = next((str(row.get("summary") or "").strip() for row in summaries
                      if row.get("rel_path") == "core/rules.md"), "")
        if not rules or ("core_summaries" in data.get("truncated_sections", []) and rules.endswith("…")):
            raise ValueError("红线档案缺失或可能被截短，已停止精简同步。请核对 core/rules.md 和开场预算。")
        lines[2] = (
            f"> {updated_day}。本次要求优先，记忆不授权。简单任务和已有依据的任务不查记忆。"
            "缺项目背景用 memory_bootstrap(project_only=True, project=项目名)，进度看项目 CURRENT.md。"
            "缺历史依据先用 memory_search 查，涉及取舍补 next_step，需上下文再用 memory_read 核对。"
        )
        if mode == "light":
            lines[2] += "个人取舍缺依据时用 memory_read 读 core/decision_style.md，个人背景读 core/profile.md。"
        if "core_summaries" in data.get("truncated_sections", []):
            lines[2] += "部分摘要不全，省略处可按需读原文。"

    for item in summaries:
        if mode == "light" and item.get("rel_path") in ("core/profile.md", "core/decision_style.md"):
            continue
        title = str(item.get("title") or item.get("rel_path") or "").strip()
        summary = str(item.get("summary") or "").strip()
        if not summary:
            continue
        lines.extend(["", f"## {title}", "", summary])

    projects = data.get("active_projects", []) if mode == "full" else []
    if projects:
        lines.extend(["", "## 当前活跃项目印象", ""])
        for item in projects:
            name = str(item.get("project") or item.get("id") or "").strip()
            summary = str(item.get("summary") or "").strip()
            if name and summary:
                lines.append(f"- **{name}**：{summary}")

    highlights = data.get("recent_highlights", []) if mode == "full" else []
    if highlights:
        lines.extend(["", "## 近期要事", ""])
        for item in highlights:
            title = str(item.get("title") or "").strip()
            project = str(item.get("project") or "").strip()
            day = str(item.get("updated_at") or "")[:10]
            if not title:
                continue
            prefix = f"[{day}] " if day else ""
            suffix = f"（{project}）" if project else ""
            lines.append(f"- {prefix}{title}{suffix}")

    pending = int(data.get("pending_proposals_count") or 0)
    if pending > 0:
        lines.extend(["", f"> 提示：当前有 {pending} 条待审核心记忆提案，可在本地工作台（`personal-memory ui`）审批。"])

    body = normalize_lf("\n".join(lines).strip())
    redacted, _ = redact_text(body)
    return redacted


def _merge_marked_block(existing: str, block: str) -> str:
    """在目标文件中原地替换标记块，未命中时追加到末尾。"""
    normalized = normalize_lf(existing)
    if _BLOCK_RE.search(normalized):
        updated = _BLOCK_RE.sub(lambda _: block, normalized, count=1)
    elif normalized.strip():
        updated = normalized.rstrip() + "\n\n" + block
    else:
        updated = block
    return updated.rstrip("\n") + "\n"


def publish_memory_snapshot(
    cfg: AppConfig,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """将当前个人记忆快照幂等发布到已配置的各端全局规则文件。"""
    if not cfg.publish.enabled and not force:
        return {"status": "disabled", "updated": [], "unchanged": [], "skipped": [], "errors": []}

    from personal_memory.mcp_server.tools import estimate_text_units

    snapshot = render_memory_snapshot(cfg)
    block = f"{BEGIN_MARKER}\n{snapshot}\n{END_MARKER}"

    targets: list[tuple[str, Path | None, bool]] = [
        ("antigravity", cfg.publish.antigravity_rule_file, True),
        ("claude", cfg.publish.claude_rule_file, False),
        ("codex", cfg.publish.codex_rule_file, False),
    ]

    updated: list[str] = []
    unchanged: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    for label, path, whole_file in targets:
        if path is None or str(path).strip() == "":
            skipped.append(label)
            continue
        # 客户端未安装（父目录不存在）时静默跳过，避免为未装工具创建多余目录。
        if not path.parent.is_dir():
            skipped.append(f"{label}:{path}")
            continue
        try:
            existing = path.read_text(encoding="utf-8") if path.is_file() else ""
            next_text = f"{block}\n" if whole_file else _merge_marked_block(existing, block)
            if normalize_lf(existing) == next_text:
                unchanged.append(str(path))
                continue
            if not dry_run:
                atomic_write_text(path, next_text)
            updated.append(str(path))
        except OSError as exc:
            errors.append(f"{label}: {exc}")

    return {
        "status": "dry_run" if dry_run else ("error" if errors and not updated else "ok"),
        "chars": len(snapshot),
        "snapshot_mode": cfg.publish.snapshot_mode,
        "estimated_units": estimate_text_units(block),
        "updated": updated,
        "unchanged": unchanged,
        "skipped": skipped,
        "errors": errors,
    }
