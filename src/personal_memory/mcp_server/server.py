"""用 MCP SDK 装配工具并启动原生 Stdio 传输。"""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent

from personal_memory.config import AppConfig
from personal_memory.mcp_server import tools

ToolResponse = Annotated[CallToolResult, dict[str, Any]]


def _tool_result(payload: dict[str, Any]) -> ToolResponse:
    """以相同的结构化字典和紧凑 JSON 文本兼容两类 MCP 客户端。"""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return CallToolResult(content=[TextContent(type="text", text=text)], structuredContent=payload)


def create_server(cfg: AppConfig) -> MCPServer:
    """将一份已加载的配置绑定到七个结构化工具。"""
    server = MCPServer(
        name="personal-memory",
        instructions=(
            "跨客户端本地记忆服务。新会话涉及过往项目、个人偏好、决策权衡或跨端背景时，"
            "优先调用 memory_bootstrap。检索命中后读取正文。写入核心层会生成待审批提案。"
        ),
        log_level="WARNING",
    )

    @server.tool(structured_output=True)
    def memory_bootstrap(cwd: str = "", project: str = "", include_projects: bool = True) -> ToolResponse:
        """获取核心摘要、当前项目及关键决策、活跃项目和待审批提案数。"""
        return _tool_result(tools.memory_bootstrap(cfg, cwd, project, include_projects))

    @server.tool(structured_output=True)
    def memory_search(
        query: str, top_k: int | None = None, project: str = "", tier_filter: str = "",
    ) -> ToolResponse:
        """检索活跃记忆摘要，可按完整项目名和层级筛选；短项目名无精确匹配时兼容旧 slug。"""
        return _tool_result(tools.memory_search(cfg, query, top_k, project, tier_filter))

    @server.tool(structured_output=True)
    def memory_read(id_or_path: str) -> ToolResponse:
        """按 ID 或仓内相对路径读取正文，读取冷层记忆会将其唤醒。"""
        return _tool_result(tools.memory_read(cfg, id_or_path))

    @server.tool(structured_output=True)
    def memory_write(
        target: Literal["inbox", "project", "episodic", "core"], title: str, content: str,
        salience: float = 0.6, tags: list[str] | None = None, project: str = "", source_agent: str = "",
        valid_until: str | None = None, related_ids: list[str] | None = None,
    ) -> ToolResponse:
        """写入记忆或追加项目背景，核心层写入转为待审批提案。

        临时事项可提供 YYYY-MM-DD 或 ISO 时间戳。空字符串表示长期有效，省略则保留已有项目卡的有效期。
        可用 related_ids 关联已知记忆 ID。
        """
        return _tool_result(tools.memory_write(
            cfg, target, title, content, salience, tags, project, source_agent, valid_until, related_ids,
        ))

    @server.tool(structured_output=True)
    def memory_deep_recall(query: str, top_k: int | None = None) -> ToolResponse:
        """只检索归档摘要。调用 memory_read 可读取正文并恢复至活跃层。"""
        return _tool_result(tools.memory_deep_recall(cfg, query, top_k))

    @server.tool(structured_output=True)
    def memory_correct(
        id_or_path: str, action: Literal["supersede", "archive"], replacement_title: str = "",
        replacement_content: str = "", reason: str = "", source_agent: str = "",
    ) -> ToolResponse:
        """更正或归档明确指定的非核心记忆。核心记忆必须走提案审批。"""
        return _tool_result(tools.memory_correct(
            cfg, id_or_path, action, replacement_title, replacement_content, reason, source_agent,
        ))

    @server.tool(structured_output=True)
    def memory_proposals(action: Literal["list", "approve", "reject"], proposal_id: str = "",
                         edited_content: str = "") -> ToolResponse:
        """列出、批准或拒绝待审提案。严禁模型自行擅自批准；仅可在用户在当次对话中明确同意或拒绝指定提案后调用 approve 或 reject。"""
        return _tool_result(tools.memory_proposals(cfg, action, proposal_id, edited_content))

    return server


def run_stdio(cfg: AppConfig) -> None:
    """初始化阶段将诊断输出转至 stderr，运行阶段由 SDK 独占协议输出流。"""
    with redirect_stdout(sys.stderr):
        server = create_server(cfg)
    server.run(transport="stdio")
