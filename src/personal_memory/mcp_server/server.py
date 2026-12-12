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
from personal_memory.storage.repo import ProjectIdentityError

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
            "无快照时调用 memory_bootstrap。已有静态快照时，首次涉及具体项目可调用 "
            "memory_bootstrap(project_only=True, cwd=当前目录) 补齐决定。长文命中可用 "
            "memory_read(id_or_path=命中ID, offset=match_offset) 直达原文。写入核心层会生成待审批提案。"
        ),
        log_level="WARNING",
    )

    @server.tool(structured_output=True)
    def memory_bootstrap(
        cwd: str = "", project: str = "", include_projects: bool = True, project_only: bool = False,
    ) -> ToolResponse:
        """获取核心摘要、当前项目及决定、近期要事和待审批数。project 优先于 cwd。

        已有静态快照时首次涉及项目可传 project_only=True，仅补当前项目卡与决定。
        include_projects 控制其他项目印象。truncated_sections 列出裁剪区段。
        """
        return _tool_result(tools.memory_bootstrap(cfg, cwd, project, include_projects, project_only))

    @server.tool(structured_output=True)
    def memory_search(
        query: str, top_k: int | None = None, project: str = "", tier_filter: str = "",
    ) -> ToolResponse:
        """检索活跃记忆，可按完整项目名和层级筛选，短项目名无精确匹配时兼容旧 slug。

        旧项目名可命中已合并的活跃主卡，跨项目归纳用 source_projects 标明来源。
        matched_excerpt 为正文命中片段，match_reason 说明来源。长文用 memory_read 的 offset=match_offset 定位。
        """
        return _tool_result(tools.memory_search(cfg, query, top_k, project, tier_filter))

    @server.tool(structured_output=True)
    def memory_read(id_or_path: str, offset: int = 0, restore: bool = False) -> ToolResponse:
        """按 ID 或仓内相对路径读取正文，默认只读归档，仅记录访问统计。

        仅在明确需要迁回活跃库时传 restore=True。恢复成功返回 reactivated=True 和新 rel_path。

        offset 为从 0 开始的正文字符偏移，可传搜索的 match_offset。每次最多 6000 字，
        按 next_offset 续读直到为空。body_hash 变化时请重新定位。
        """
        try:
            return _tool_result(tools.memory_read(cfg, id_or_path, offset, restore=restore))
        except ProjectIdentityError as exc:
            # SDK 会隐藏普通异常的详情。只透出受控的原件冲突说明。
            return CallToolResult(isError=True, content=[TextContent(type="text", text=str(exc))])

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
    def memory_deep_recall(query: str, top_k: int | None = None, project: str | None = None) -> ToolResponse:
        """只检索归档，可传 project 精确筛选项目。memory_read 默认只读，显式传 restore=True 才恢复。"""
        return _tool_result(tools.memory_deep_recall(cfg, query, top_k, project))

    @server.tool(structured_output=True)
    def memory_correct(
        id_or_path: str, action: Literal["supersede", "archive"], replacement_title: str = "",
        replacement_content: str = "", reason: str = "", source_agent: str = "",
        new_content: str | None = None, valid_until: str | None = None,
    ) -> ToolResponse:
        """更正或归档明确指定的非核心记忆。核心记忆必须走提案审批。

        supersede 可用 replacement_content 或 new_content 提供新正文。活跃项目卡原地更正并保留历史。
        默认继承有效期，可传 valid_until 覆写，空字符串表示长期有效。
        """
        return _tool_result(tools.memory_correct(
            cfg, id_or_path, action, replacement_title, replacement_content, reason, source_agent,
            new_content=new_content, valid_until=valid_until,
        ))

    @server.tool(structured_output=True)
    def memory_proposals(action: Literal["list", "approve", "reject"], proposal_id: str = "",
                         edited_content: str = "") -> ToolResponse:
        """列出、批准或拒绝待审提案。仅可在用户在当次对话中明确同意或拒绝指定提案后调用 approve 或 reject。

        严禁模型自行批准。审批结果用 git_status 和 git_commit_sha 报告数据仓快照，
        publish_status 和 publish_errors 报告多端静态快照同步情况。
        """
        return _tool_result(tools.memory_proposals(cfg, action, proposal_id, edited_content))

    return server


def run_stdio(cfg: AppConfig) -> None:
    """初始化阶段将诊断输出转至 stderr，运行阶段由 SDK 独占协议输出流。"""
    with redirect_stdout(sys.stderr):
        server = create_server(cfg)
    server.run(transport="stdio")
