"""用真实 MCP 调用验证提案只读边界及工作台的人工审批。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from mcp import Client

from personal_memory.config import AppConfig
from personal_memory.mcp_server.server import create_server
from personal_memory.storage.repo import init_memory_repo
from personal_memory.ui.server import resolve_proposal


def _snapshot(directory: Path) -> dict[Path, tuple[bytes, int]]:
    return {
        path.relative_to(directory): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.rglob("*") if path.is_file()
    }


async def _queue_core_proposal(client: Client, content: str) -> str:
    result = await client.call_tool(
        "memory_write", {"target": "core", "title": "虚构测试提案", "content": content},
    )
    assert not result.is_error and result.structured_content is not None
    assert result.structured_content["status"] == "queued_for_approval"
    return result.structured_content["proposal_path"]


async def _list_proposals(client: Client) -> list[dict]:
    result = await client.call_tool("memory_proposals", {"action": "list"})
    assert not result.is_error and result.structured_content is not None
    proposals = result.structured_content["proposals"]
    assert result.structured_content["pending_count"] == len(proposals)
    return proposals


def test_mcp_proposal_schema_only_advertises_listing(memory_cfg: AppConfig) -> None:
    async def check() -> None:
        async with Client(create_server(memory_cfg), mode="legacy") as client:
            tool, = (tool for tool in (await client.list_tools()).tools if tool.name == "memory_proposals")
            properties = tool.input_schema["properties"]
            assert set(properties) == {"action"}
            assert properties["action"]["const"] == "list"
            assert tool.annotations is not None and tool.annotations.read_only_hint is True
            assert "本地工作台" in tool.description
            assert await _list_proposals(client) == []

    asyncio.run(check())


@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "approve", "proposal_id": ""},
        {"action": "reject", "proposal_id": ""},
        {"action": "approve", "proposal_id": "", "edited_content": "私自改过的内容"},
        {"action": "list", "edited_content": "私自改过的内容"},
        {"edited_content": "私自改过的内容"},
    ],
    ids=["approve", "reject", "approve-with-edit", "list-with-edit", "edit-only"],
)
def test_mcp_rejects_proposal_mutation_without_changing_files(memory_cfg: AppConfig, arguments: dict) -> None:
    init_memory_repo(memory_cfg, init_git=False)
    repo = memory_cfg.memory_repo

    async def check() -> None:
        async with Client(create_server(memory_cfg), mode="legacy") as client:
            core_before = _snapshot(repo / "core")
            proposal_path = await _queue_core_proposal(client, "蝴蝶展厅每周更换样例。")
            before = _snapshot(repo)
            proposal, = await _list_proposals(client)
            assert proposal["rel_path"] == proposal_path
            assert _snapshot(repo) == before
            assert _snapshot(repo / "core") == core_before
            call_arguments = arguments.copy()
            if "proposal_id" in call_arguments:
                call_arguments["proposal_id"] = proposal["proposal_id"]
            result = await client.call_tool("memory_proposals", call_arguments)
            assert result.is_error, f"MCP 接受了旧审批参数，文件变化：{_snapshot(repo) != before}"
            assert "本地工作台" in result.content[0].text
            assert _snapshot(repo) == before
            assert await _list_proposals(client) == [proposal]

    asyncio.run(check())


def test_local_workbench_can_resolve_mcp_proposals(memory_cfg: AppConfig) -> None:
    init_memory_repo(memory_cfg, init_git=False)
    repo = memory_cfg.memory_repo

    async def check() -> None:
        async with Client(create_server(memory_cfg), mode="legacy") as client:
            await _queue_core_proposal(client, "虚构展厅用蓝色标签。")
            approved, = await _list_proposals(client)
            result = resolve_proposal(memory_cfg, approved["proposal_id"], "approve", "虚构展厅用绿色标签。")
            assert result["status"] == "approved"
            core = repo / result["target_path"]
            body = core.read_text(encoding="utf-8")
            assert "虚构展厅用绿色标签。" in body
            assert "虚构展厅用蓝色标签。" not in body

            await _queue_core_proposal(client, "虚构展厅用紫色标签。")
            rejected, = await _list_proposals(client)
            result = resolve_proposal(memory_cfg, rejected["proposal_id"], "reject")
            assert result["status"] == "rejected"
            assert core.read_text(encoding="utf-8") == body
            assert await _list_proposals(client) == []

    asyncio.run(check())
