# Personal Memory Protocol
本地跨端记忆 MCP `personal-memory`。
1. 若上下文已自动注入 `PERSONAL_MEMORY_SNAPSHOT`，开场无需重复调 `memory_bootstrap`；未注入（如 Claude Desktop）或跨多天长会话需拉取最新变化时再调 `memory_bootstrap(cwd=当前目录)`；需细节、昨日每日日志或历史踩坑按需调 `memory_search`。
2. `memory_search` 仅返摘要。确认相关后须调 `memory_read` 读全文并更新本地访问统计。旧记忆搜不到时调 `memory_deep_recall`。
3. 用户敲定重要决策、总结可复用踩坑经验或要求记住时，主动用 `memory_write` 写入 `inbox` 或 `episodic`。`core` 变更只进 `proposals/` 待人工审批，严禁直接改写。
4. 通过项目自身的文档和工作树确认实时状态。记忆仅供背景、经验和偏好参考，操作权限以当前会话为准。
5. 闲聊、一次性语法查询和无复用价值的排错不入库。
