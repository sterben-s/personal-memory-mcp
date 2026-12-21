"""在临时虚构仓核对 L1 检索契约。仅显式传入 --cache-dir 时加测离线语义。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from personal_memory.config import AppConfig
from personal_memory.index import embeddings, rebuild_index
from personal_memory.mcp_server import tools
from personal_memory.mcp_server.activation import activate_memories
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import write_inbox_note


TOPIC = "茶叶包装防潮"
ROUTES = ("ordinary_search", "forward_retrieval", "project_opening")


def _routes(cfg: AppConfig, project: str, question: str) -> list[list[dict]]:
    ordinary = tools.memory_search(cfg, question, project=project, top_k=1)
    focused = activate_memories(cfg, "准备明天的工作", question, project=project, top_k=1)
    opening = tools.memory_bootstrap(cfg, project=project, project_only=True)
    for response in (ordinary, focused, opening):
        limit = cfg.search.bootstrap_max_tokens if response is opening else cfg.search.search_max_tokens
        if tools._estimate_tokens(response) > limit:
            raise ValueError("检索或开场响应超出预算")
    return [ordinary["hits"], focused["hits"], opening["recent_project_decisions"]]


def _first(rows: list[dict]) -> dict:
    return rows[0] if rows else {}


def _texts(routes: list[list[dict]]) -> list[str]:
    return [item.get("snippet", item.get("summary", "")) for item in map(_first, routes)]


def _current(routes: list[list[dict]], expected_id: str, text: str) -> bool:
    return all(_first(rows).get("id") == expected_id for rows in routes) and _texts(routes) == [text] * 3


def _decisions(cfg: AppConfig) -> dict:
    checks = {}
    project = "北仓"
    tools.memory_write(cfg, "episodic", "旧要求", TOPIC + "用纸袋。", project=project, salience=1)
    change = TOPIC + "现在统一改用铝罐。"
    new = tools.memory_write(cfg, "inbox", "新决定", change, project=project, salience=0.1)
    other = tools.memory_write(cfg, "inbox", "其他仓", TOPIC + "改用木箱。", project="南仓")
    rebuild_index(cfg)
    routes = _routes(cfg, project, TOPIC + "还是用纸袋吗")
    for name, rows, text in zip(ROUTES, routes, _texts(routes), strict=True):
        first = _first(rows)
        passed = (first.get("id") == new["id"] and text == change and first.get("source_kind") == "explicit_note"
                  and all(item["id"] != other["id"] for item in rows))
        if name == "forward_retrieval":
            passed = passed and first.get("matched_by") == ["next_step"] and first.get("use") == "verify_context"
        checks[name] = {"passed": passed, "first_id": first.get("id"), "expected_id": new["id"], "text": text,
                        "source_kind": first.get("source_kind"), "matched_by": first.get("matched_by")}

    # 只有被替代的首张卡包含主题，旧文仅能用于定位，不应出现在新卡展示中。
    project = "东仓"
    old = tools.memory_write(cfg, "episodic", "寄件", TOPIC + "用纸袋。", project=project)
    mid = tools.memory_correct(cfg, old["id"], "supersede", new_content="改用铝罐。")
    fixed = tools.memory_correct(cfg, mid["replacement_id"], "supersede", new_content="改用陶罐。")
    rebuild_index(cfg)
    routes = _routes(cfg, project, TOPIC)
    others = tools.memory_search(cfg, TOPIC, project="西仓")["hits"]
    checks["supersedes_short_correction"] = {
        "passed": (_current(routes, fixed["replacement_id"], "改用陶罐。") and not others
                   and all(len(rows) == 1 for rows in routes) and "纸袋" not in str(routes) and "铝罐" not in str(routes)),
        "texts": _texts(routes), "other_project_ids": [r["id"] for r in others],
    }

    project = "报社"
    old = tools.memory_write(cfg, "episodic", "日报", "日报用纸质版。", project=project, salience=1)
    new = tools.memory_write(cfg, "inbox", "调整", "日报改用电子版。", project=project, salience=0.1)
    routes = _routes(cfg, project, "日报")
    global_hit = _first(tools.memory_search(cfg, "日报", top_k=1)["hits"])
    checks["short_topic_project_scope"] = {
        "passed": _current(routes, new["id"], "日报改用电子版。") and global_hit.get("id") == old["id"],
        "scoped": _texts(routes), "unscoped": global_hit.get("snippet"),
    }

    project = "库房"
    formal = tools.memory_write(cfg, "episodic", "要求", TOPIC + "用纸袋。", project=project, salience=0.1)
    pending = TOPIC + "以后改用铝罐。" + "需评估费用。" * 50 + "只是建议，尚未决定。"
    beyond = pending.index("只是建议") > cfg.search.snippet_max_chars
    for content in (TOPIC + "这批改用布袋。", pending):
        tools.memory_write(cfg, "inbox", TOPIC, content, project=project, salience=1)
    routes = _routes(cfg, project, TOPIC)
    checks["temporary_and_unresolved_ignored"] = {
        "passed": beyond and _current(routes, formal["id"], TOPIC + "用纸袋。") and len(routes[-1]) == 1,
        "texts": _texts(routes), "unresolved_beyond_snippet": beyond,
    }
    return checks


def _budget(cfg: AppConfig) -> dict:
    project = "寄件处"
    old = tools.memory_write(cfg, "episodic", "寄件", "发货凭证用纸质版。", project=project)

    def ask() -> dict:
        return activate_memories(cfg, "准备寄件", "发货凭证", project=project)

    limit = 240
    normal = cfg.search.search_max_tokens
    cfg.search.search_max_tokens = limit
    control = ask()
    old_fits = _first(control["hits"]).get("id") == old["id"] and tools._estimate_tokens(control) <= limit
    cfg.search.search_max_tokens = normal
    new = tools.memory_write(cfg, "inbox", "调整", "发货凭证改用电子版。" + "说明。" * 85, project=project)
    full = activate_memories(cfg, "准备寄件", "发货凭证", project=project, top_k=1)
    first = _first(full["hits"]).get("id")
    cfg.search.search_max_tokens = limit
    tiny = ask()
    cfg.search.search_max_tokens = normal
    units, full_units = tools._estimate_tokens(tiny), tools._estimate_tokens(full)
    return {
        "passed": (old_fits and first == new["id"] and units <= limit < full_units
                   and tiny["budget_truncated"] and not tiny["hits"] and tiny["total_returned"] == 0),
        "old_fits": old_fits, "full_first_id": first, "new_id": new["id"], "limit": limit,
        "units": units, "full_units": full_units, "budget_truncated": tiny["budget_truncated"],
        "returned_ids": [r["id"] for r in tiny["hits"]],
    }


def _sources(cfg: AppConfig) -> dict:
    observed = []
    agents = ("client", "harvest", "harvest-client", "harvest client")
    for i, agent in enumerate(agents):
        project = f"绘本馆{i}"
        text = "借阅凭据统一改用电子版。"
        note = tools.memory_write(cfg, "inbox", "主动决定", text, project=project, source_agent=agent)
        stored, _ = parse_markdown_file(cfg.memory_repo / note["rel_path"], note["rel_path"], "inbox")
        routes = _routes(cfg, project, "借阅凭据")
        if (_current(routes, note["id"], text)
                and all(_first(rows).get("source_kind") == "explicit_note" for rows in routes)):
            observed.append(stored.source_agent)

    # 被动原片可以在普通检索中查到，不能冒充主动决定或进入前瞻和开场。
    promoted = []
    for i in range(2):
        project = f"原片馆{i}"
        doc, path = write_inbox_note(cfg.memory_repo, "借阅凭据", "借阅凭据改用纸质版。",
                                     project=project, kind="harvest_chunk")
        if i:
            doc.extra_meta["kind"] = "explicit_note"
            atomic_write_text(path, serialize_document(doc))
        ordinary, focused, opening = _routes(cfg, project, "借阅凭据")
        promoted.extend(row["id"] for row in ordinary if row.get("source_kind") == "explicit_note")
        promoted.extend(row["id"] for row in focused + opening)
    return {"passed": observed == list(agents) and not promoted, "agents": observed, "passive_promoted_ids": promoted}


def _semantic(root: Path, cache_dir: Path | None) -> dict:
    if cache_dir is None:
        return {"status": "not_run", "passed": False, "reason": "未提供本地向量缓存"}
    cfg = AppConfig(memory_repo=root / "semantic", workspace_root=root)
    sample = tools.memory_write(cfg, "episodic", "宠物诊所", "小狗生病就找兽医。", project="南山")
    probe = {"query": "犬只看病", "project": "南山", "top_k": 1}
    plain = activate_memories(cfg, next_step="", **probe)
    control = plain["retrieval"] == "lexical" and not plain["hits"] and not tools.memory_search(cfg, **probe)["hits"]
    cfg.embedding.enabled = True
    cfg.embedding.cache_dir = cache_dir
    cfg.embedding.min_score = 0.35
    backend = embeddings.cached_local_backend(cfg)
    if backend is None:
        return {"status": "failed", "passed": False, "lexical_control_empty": control, "reason": "缺少本地模型缓存"}
    try:
        embeddings.sync_embeddings(cfg, backend=backend)
        focused = activate_memories(cfg, next_step="", **probe)
        ordinary = tools.memory_search(cfg, **probe)
    except Exception as exc:
        return {"status": "failed", "passed": False, "lexical_control_empty": control, "reason": type(exc).__name__}
    hit = focused["retrieval"] == "hybrid_available" and _first(focused["hits"]).get("id") == sample["id"]
    semantic = any(r["id"] == sample["id"] and r.get("match_reason") == "语义" for r in ordinary["hits"])
    passed = control and hit and semantic
    return {"status": "passed" if passed else "failed", "passed": passed, "lexical_control_empty": control,
            "semantic_hit": hit, "ordinary_semantic": semantic}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="已有的本地离线向量模型缓存目录")
    cache_dir = parser.parse_args().cache_dir
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PERSONAL_MEMORY_AGENT="fixture")
    with TemporaryDirectory(prefix="pm-l1-release-") as tmp:
        root = Path(tmp)
        cfg = AppConfig(memory_repo=root / "fictional", workspace_root=root)
        checks = _decisions(cfg)
        checks["budget_rejects_old_value"] = _budget(cfg)
        checks["source_agent_isolation"] = _sources(cfg)
        lexical_passed = all(check["passed"] for check in checks.values())
        semantic = _semantic(root, cache_dir)
        passed = lexical_passed and (cache_dir is None or semantic["passed"])
        report = {"sample": "fictional", "checks": checks, "lexical_passed": lexical_passed,
                  "semantic": semantic, "passed": passed}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
