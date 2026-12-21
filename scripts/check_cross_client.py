"""在临时仓用 4 个独立 Stdio 进程核对写后可见性。模拟端名，不调用真实客户端。"""

import argparse
import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from mcp import Client, StdioServerParameters

from personal_memory.config import AppConfig
from personal_memory.mcp_server.activation import activate_memories
from personal_memory.mcp_server.tools import _estimate_tokens
from personal_memory.storage.repo import write_inbox_note

LABELS = ("codex", "claude-code", "antigravity", "claude-desktop")


async def check(root: Path, cache_dir: Path | None = None) -> dict:
    repo = root / "fictional"
    repo.mkdir()
    config = root / "isolated.toml"
    settings = f'[paths]\nmemory_repo = "{repo.as_posix()}"\nworkspace_root = "{root.as_posix()}"\n'
    if cache_dir:
        settings += ('[embedding]\nenabled = true\nprovider = "local"\nmin_score = 0.35\n'
                     f'cache_dir = {json.dumps(cache_dir.as_posix())}\n')
    config.write_text(settings, encoding="utf-8")
    write_inbox_note(repo, "茶叶包装防潮", "茶叶包装防潮统一改用塑料瓶。", project="北仓", kind="harvest_chunk")
    report = {"model": "local" if cache_dir else "off", "operations": []}

    def parameters(label):
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA")
               if k in os.environ}
        env.update(PERSONAL_MEMORY_REPO=str(repo), PERSONAL_MEMORY_CONFIG=str(config),
                   PERSONAL_MEMORY_AGENT=label, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", PYTHONIOENCODING="utf-8")
        return StdioServerParameters(command=sys.executable, args=["-B", "-m", "personal_memory.cli", "serve"],
                                     cwd=root, env=env)

    async with AsyncExitStack() as stack:
        clients = []
        for label in LABELS:
            t0 = perf_counter()
            clients.append(await stack.enter_async_context(Client(parameters(label), read_timeout_seconds=60)))
            report.setdefault("startup_ms", []).append(round((perf_counter() - t0) * 1000))

        async def call(i, tool, **args):
            start = perf_counter()
            result = await clients[i].call_tool("memory_" + tool, args)
            elapsed = round((perf_counter() - start) * 1000, 1)
            if result.is_error or result.structured_content is None:
                raise RuntimeError((tool, result.content))
            out = result.structured_content
            report["operations"].append([LABELS[i], tool, elapsed, _estimate_tokens(out)])
            return out

        topic = "茶叶包装防潮"
        scope = {"project": "北仓"}
        old = await call(0, "write", target="episodic", title=topic, content=topic+"用纸袋。", **scope)
        new = await call(1, "write", target="inbox", title="新决定", content=topic+"现在统一改用铝罐。", **scope)
        ask = {"query": "明天寄茶叶", "next_step": topic, "top_k": 1}
        focused = await call(2, "search", **ask, **scope)
        hit, = focused["hits"]
        assert hit["id"] == new["id"] and hit["source_kind"] == "explicit_note", hit
        assert "铝罐" in hit["snippet"]
        ordinary = await call(3, "search", query=topic, top_k=1, **scope)
        assert ordinary["hits"][0]["id"] == new["id"], ordinary
        await call(1, "write", target="inbox", title="借用通知", content="本次临时借用会议室，下次照旧。", **scope)
        decision = await call(0, "bootstrap", project_only=True, **scope)
        assert decision["recent_project_decisions"][0]["id"] == new["id"]
        assert not (await call(2, "search", **ask, project="南仓"))["hits"]
        assert not (await call(3, "search", query="怎么调琴", next_step="节拍器设置", **scope))["hits"]
        changed = await call(1, "correct", id_or_path=old["id"], action="supersede", new_content=topic+"现已明确改用陶罐。")
        for i in (0, 2, 3):
            result = await call(i, "search", **ask, **scope)
            assert result["hits"][0]["id"] == changed["replacement_id"], result
            assert "陶罐" in result["hits"][0]["snippet"]
        old_value = topic + "改用铝罐了吗"
        assert (await call(0, "search", query=old_value, top_k=1, **scope))["hits"][0]["id"] == changed["replacement_id"]
        assert (await call(2, "search", query="寄茶", next_step=old_value, top_k=1,
                           **scope))["hits"][0]["id"] == changed["replacement_id"]
        # 另一项目直接更正刚入箱的一条，不能退回原正式卡。
        other = {"project": "东仓"}
        await call(1, "write", target="episodic", title=topic, content=topic+"用纸袋。", **other)
        fresh = await call(0, "write", target="inbox", title=topic, content=topic+"以后只用铝罐。", **other)
        fixed = await call(3, "correct", id_or_path=fresh["id"], action="supersede", new_content=topic+"用陶罐。")
        assert (await call(1, "search", query=topic, top_k=1, **other))["hits"][0]["id"] == fixed["replacement_id"]
        assert (await call(2, "search", **ask, **other))["hits"][0]["id"] == fixed["replacement_id"]
        await call(2, "write", target="core", title="格式", content="交接单写明到货日期。")
        entry, = (await call(1, "proposals", action="list"))["proposals"]
        for action in ("approve", "reject"):
            refused = await clients[0].call_tool("memory_proposals", {
                "action": action, "proposal_id": entry["proposal_id"]})
            assert refused.is_error
        assert (await call(3, "proposals", action="list"))["pending_count"] == 1
        report["retrieval"] = [focused["retrieval"], result["retrieval"]]
        report["cross_client_passed"] = True
        report["cold_fallback"] = cache_dir is not None and focused["retrieval"] == "lexical"
        report["passed"] = True
        if cache_dir is not None:
            # 同一仓、同一问题。禁用向量时必须查不到，开启后由另一进程找回指定卡。
            probe = {"project": "南山", "query": "犬只看病", "top_k": 1}
            sample = await call(0, "write", target="episodic", project=probe["project"],
                                title="宠物诊所", content="小狗生病就找兽医。")
            plain = AppConfig(memory_repo=repo, workspace_root=root)
            control = activate_memories(plain, next_step="", **probe)
            report["lexical_control_empty"] = control["retrieval"] == "lexical" and not control["hits"]
            # 写入只短等后台向量，读进程也可能还在预热。只在有任务可等待时重试。
            deadline = perf_counter() + 30
            while True:
                answer = await call(2, "search", next_step="", **probe)
                if (answer["hits"] or sample.get("embedding_status") not in ("ready", "queued")
                        or perf_counter() >= deadline):
                    break
                await asyncio.sleep(0.2)
            report["semantic_hit"] = False
            if answer["retrieval"] == "hybrid_available" and [h["id"] for h in answer["hits"]] == [sample["id"]]:
                ordinary = await call(2, "search", **probe)
                report["semantic_hit"] = any(h["id"] == sample["id"] and h["match_reason"] == "语义"
                                             for h in ordinary["hits"])
            report["passed"] = report["lexical_control_empty"] and report["semantic_hit"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="可选，已有本地离线语义模型缓存")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pm-cross-") as tmp:
        report = asyncio.run(check(Path(tmp), args.cache_dir))
        print(json.dumps(report, ensure_ascii=False))
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
