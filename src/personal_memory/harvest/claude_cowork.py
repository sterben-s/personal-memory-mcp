"""Claude-3p Cowork 主会话解析器。"""

from collections.abc import Iterable
from pathlib import Path, PureWindowsPath

from personal_memory.config import AppConfig
from personal_memory.harvest.claude_code import ClaudeCodeSource


class ClaudeCoworkSource(ClaudeCodeSource):
    """复用 Claude 聊天块白名单，只发现 Cowork 主会话。"""

    source_agent = "claude-cowork"

    def iter_paths(self, cfg: AppConfig) -> Iterable[Path]:
        """排除遥测 NDJSON、重复审计 JSONL 和子代理。"""
        root = cfg.harvest.claude_cowork_dir
        return (path for path in root.glob("**/projects/session/*.jsonl") if path.is_file()
                and all(part.casefold() != "subagents" for part in path.relative_to(root).parts[:-1]))

    def project_hint(self, path: Path, cwd: str) -> str:
        """从行内工作目录提取项目名，忽略路径中的不透明 ID。"""
        return PureWindowsPath(cwd).name
