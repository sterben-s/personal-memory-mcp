# Personal Memory Protocol
本地跨端记忆 MCP `personal-memory`。
1. 简单任务、已有充分依据时不查。无快照且缺背景时用 `memory_bootstrap(cwd=当前目录)`。已有快照不重复加载核心。
2. 缺历史依据用 `memory_search`。问到近期工作进展或安排、同事或客户约定、个人偏好或习惯时，主动先用 `memory_search`，可筛选已同步的微信工作交接（`project="wechat-work"`）或个人沟通（`project="wechat-personal"`）。涉及选择时把下一步要判断的事写入 `next_step`，不预设答案。摘要不全、依据冲突或需要原话时再用 `memory_read` 核对。旧事没找到可用 `memory_deep_recall`。
3. 经当次授权用 `memory_write` 保存重要决定或经验。要替换旧决定先核对再用 `memory_correct`。临时改口限当次。待整理记录仅作线索。
4. 以当次要求为准。进度和验收看项目 `CURRENT.md` 与工作树。历史记忆不授予操作权限。
5. 核心变更只进 `proposals/`，由本人在本机工作台审批。闲聊和一次性查询不入库。
6. 已有快照且缺项目依据时用 `memory_bootstrap(project_only=True, cwd=当前目录)`，可用 `project` 指定项目。
7. 需要核对长文时，`memory_read(id_or_path=命中ID, offset=match_offset)` 直达原文，按 `next_offset` 续读。若 `body_hash` 变化，重新定位。
