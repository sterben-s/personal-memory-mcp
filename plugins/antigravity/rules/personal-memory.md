# Personal Memory Protocol
本地跨端记忆 MCP `personal-memory`。
1. 若上下文已自动注入 `PERSONAL_MEMORY_SNAPSHOT`，开场无需重复调 `memory_bootstrap`；未注入（如 Claude Desktop）或跨多天长会话需拉取最新变化时再调 `memory_bootstrap(cwd=当前目录)`；需细节、昨日每日日志或历史踩坑按需调 `memory_search`。
2. `memory_search` 仅返摘要。确认相关后须调 `memory_read` 读全文并更新本地访问统计。旧记忆搜不到时调 `memory_deep_recall`。
3. 用户敲定重要决策、总结可复用踩坑经验或要求记住时，主动用 `memory_write` 写入 `inbox` 或 `episodic`。`core` 变更只进 `proposals/` 待人工审批，严禁直接改写。
4. 通过项目自身的文档和工作树确认实时状态。记忆仅供背景、经验和偏好参考，操作权限以当前会话为准。
5. 闲聊、一次性语法查询和无复用价值的排错不入库。
6. 已有静态快照时，首次涉及具体项目可用 `memory_bootstrap(project_only=True, cwd=当前目录)` 补齐项目卡与有效决定。
7. 长文搜索命中后用 `memory_read(id_or_path=命中ID, offset=match_offset)` 直达原文，按 `next_offset` 续读。`body_hash` 变化时重新定位。冷库检索可传 `project` 限定项目。
