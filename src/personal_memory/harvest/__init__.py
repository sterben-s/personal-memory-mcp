"""本地会话采集和增量调度入口。"""

from personal_memory.harvest.antigravity import AntigravitySource
from personal_memory.harvest.base import HarvestSource, run_harvest
from personal_memory.harvest.claude_code import ClaudeCodeSource
from personal_memory.harvest.claude_cowork import ClaudeCoworkSource
from personal_memory.harvest.codex import CodexSource
from personal_memory.harvest.wechat import WeChatSource

DEFAULT_SOURCES: tuple[HarvestSource, ...] = (
    AntigravitySource(), ClaudeCodeSource(), ClaudeCoworkSource(), CodexSource(), WeChatSource(),
)

__all__ = ["DEFAULT_SOURCES", "run_harvest"]
