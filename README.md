# personal-memory-mcp

把不同 AI 客户端里的项目背景、决策和可复用经验，保存在自己可检索、可编辑的本地 Markdown 数据仓。通过 Stdio MCP 在客户端调用，也可以在「梦境星流」工作台阅读记忆、查看演变脉络和审批提案。

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB) [![MIT License](https://img.shields.io/badge/license-MIT-207247)](LICENSE) ![MCP](https://img.shields.io/badge/protocol-MCP-5B4BA2) ![Local-First](https://img.shields.io/badge/architecture-local--first-245B7C)

![梦境星流工作台首页](docs/assets/home-starlight.jpg)

[详细技术设计](docs/详细技术设计方案.md)

## 为什么做这个项目

换客户端或重开会话时，已经验证过的方案不该从头解释。长期记忆又需要能查证、纠错、归档，并避免把一时的对话当成永久偏好。

- **Markdown 是唯一真相源。** 记忆正文和元数据留在独立数据仓，SQLite 索引可重建。
- **动静分离。** 浏览和检索的访问统计写 SQLite，日常读取不会在 Markdown 或 Git 工作树产生变更。
- **核心记忆由人审批。** 模型可以提出变更。你在本地工作台确认后才更新核心档案。聊天工具只能查看提案。
- **本地优先。** 存储、搜索、收割和工作台在本机运行。模型整理、全局快照同步及自动收割均可单独配置。

## 功能

| 能力 | 用途 |
| --- | --- |
| 四端 Stdio MCP | Antigravity、Claude Code、Codex、Claude Desktop 共用数据仓。可选把开场快照写入支持规则文件的客户端，其他场景调用 `memory_bootstrap`。 |
| 中文混合检索 | 默认使用 jieba 分词和 SQLite FTS5 `trigram`，可选叠加语义向量召回。命中结果可带正文片段和读取偏移，响应受预算约束。 |
| 白天收割、日梦、周梦、月梦 | 按北京时间自然日采集并脱敏。日梦按批核对碎片去向并保留失败原片，周梦合并跨天重复并校验有效期，月梦沉淀跨周经验并记录跨项目合并来源。 |
| 有效期与冷库 | 用 `valid_until` 记录期限。做梦时沉降符合条件的条目，冷库可检索和只读查阅，也可显式恢复。有来源记录时优先沿用原目录和路径。 |
| 记忆演变脉络 | 通过 `supersedes` 保留替代关系，通过 `related_ids` 或 `[[wikilink]]` 记录引用及反向引用。库藏脉络支持按项目筛选。 |
| 梦境星流工作台 | 支持搜索、库藏纠错、提案审批、侧写、晨报和体检。首页展示活跃项目卡总数，脉络按需加载，开场可用快捷键跳过。 |

## 架构与数据目录

```text
Agent / SDK ── Stdio MCP ─┐
浏览器 ── 本机 HTTP ──────┼── Markdown 数据仓 ⟷ SQLite WAL / FTS5
CLI / Windows 计划任务 ───┘          ▲
本地会话 ── 可选收割 / 脱敏 ── 待整理 ── 可选日梦 / 周梦 / 月梦
```

```text
~/ai-memory/                 独立数据仓
├── config.toml              本地配置
├── core/                    四份经确认的核心档案
├── projects/                项目背景卡
├── episodic/                决策、复盘和工程经验
├── daily/                   每日进展摘要
├── inbox/
│   ├── pending/             待整理碎片
│   ├── backfill/            独立的历史回溯队列
│   └── processed/           已整理的原始碎片
├── proposals/               核心变更提案
├── archive/                 冷库
├── protocols/               客户端协作协议
├── logs/                    晨报、周报、月报
└── .index/                  派生 SQLite 索引与运行状态
```

## 5 分钟快速开始

需要 Python 3.12+（SQLite 含 FTS5 与 `trigram`）和 Git。安装好 Git 后请打开新终端。

### 1. 安装并初始化

在源码目录执行。Windows PowerShell 可以直接调用虚拟环境里的命令，无需激活环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\personal-memory.exe init
.\.venv\Scripts\personal-memory.exe doctor
```

在 macOS 或 Linux 上执行 `python3.12 -m venv .venv`，随后用 `.venv/bin/python -m pip install -e .` 和 `.venv/bin/personal-memory init`。默认数据仓是 `~/ai-memory`。指定其他位置时，在子命令前加 `--repo "<数据仓路径>"`，或为进程配置 `PERSONAL_MEMORY_REPO`。`init --no-git` 可以跳过数据仓的 Git 初始化。

### 2. 连接 MCP 客户端

Windows 可先预览安装计划。去掉 `-DryRun` 后执行写入，已有客户端配置会备份。使用非默认数据仓时传 `-MemoryRepo`。修改配置后重新连接客户端。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_clients.ps1 -DryRun -NoClipboard
```

手动安装时，在支持 `mcpServers` 的客户端使用以下配置。把 `command` 替换成虚拟环境中 `personal-memory` 的绝对路径（Windows 使用 `.venv/Scripts/personal-memory.exe`，macOS 和 Linux 使用 `.venv/bin/personal-memory`）。Codex 的对应配置节是 `[mcp_servers.personal-memory]`，字段为 `command`、`args`、`env`。

```json
{
  "mcpServers": {
    "personal-memory": {
      "command": "/path/to/personal-memory-mcp/.venv/bin/personal-memory",
      "args": ["serve"],
      "env": { "PERSONAL_MEMORY_REPO": "~/ai-memory" }
    }
  }
}
```

首次连接可调用 `memory_bootstrap`，然后写入一条不含敏感信息的示例记忆。Antigravity 的完整模板在 [`plugins/antigravity/`](plugins/antigravity/)。

### 3. 打开梦境星流

```powershell
.\.venv\Scripts\personal-memory.exe ui
```

访问 `http://127.0.0.1:3789/`。在星海首页按 `Esc` 可跳过开场动画，焦点离开输入框、按钮等交互控件时，也可用 `Space`、`Enter` 跳过，或用 `/` 跳过并聚焦搜索。界面支持减少动态效果设置。

在库藏打开详情后可返回原搜索。活跃项目卡和情景卡可在详情内更正，保存后可用原检索词复查。提案页可切换整篇对照和逐行差异，查看实际来源。「稍后看」只调整当前页面的提案顺序，「拒绝此提案」会写入审批决定。晨报、周报和月报中通过校验的内部引用可点击打开。

Windows 用户可用 `scripts/register_ui_task.ps1 -Action Register -DryRun` 预览登录后常驻任务，再去掉 `-DryRun` 安装。按需运行可用 `ui --no-open`，指定独立端口可用 `ui --port 3799`。

### 4. 按需配置收割与做梦

收割时先辨别消息来源。Codex 排除已标记的子代理和自动任务，Claude Code 与 Cowork 在混合会话中按轮次过滤，Antigravity 按父会话登记排除子会话。旧日志缺少来源标记时仍可能混入自动输入。升级后既有碎片和记忆不会自动改写，历史清理要另做备份并核对来源。

在数据仓的 `config.toml` 中参照 [配置模板](config.example.toml) 设置来源、排除规则和模型端点。确认会话目录后将 `[harvest].enabled` 设为 `true`。准备好支持 JSON 响应与用量统计的 OpenAI 兼容端点后，再为 `[dream]` 填入 `base_url`、`model` 并启用。远程端点需要 HTTPS，真实密钥由 `DEEPSEEK_API_KEY` 环境变量或仓外密钥文件提供。周梦、月梦和核心精简仅使用回环端点。

```text
personal-memory harvest --since-days 7 --dry-run
personal-memory dream --dry-run --skip-harvest --no-backfill
personal-memory dream --wait-lock 60 --no-backfill --json
personal-memory weekly-dream --days 7 --dry-run
personal-memory monthly-dream --days 30 --dry-run
personal-memory compact-core --dry-run
```

日梦情景卡优先保留用户本人表达的目的、当时的约束、取舍与否决、自述原因，以及结果或待核事项。正文建议约 400 字，脱敏后在 8000 字以内的完整正文会全部保留。正文超长或有明显残句时，整批原片留在原队列并记录失败原因。日梦逐卡将已对账的 `source_ids` 写入 Markdown 元数据。旧卡缺少来源时，只能借助可用原片人工核对。

日梦按来源区分用户原话、提炼摘要、推测和临时要求。带保留内容的旧格式回复缺少来源时，整批原片留在队列。要把某句话记为本人原话，内容必须与一个可信用户轮次完整匹配。日梦提出核心修改还须列出来自不同会话的完整表态，进入提案后仍需人工决定。看不见来源的旧卡只能当作查找线索。

遇到模型输出校验失败或用量异常，按原件指纹记录失败次数，下一轮将受影响的即时原片分小批处理。没有逐片记录的旧仓以运行时间作初步分组。不会因此立即重发失败批次。遇到服务用量不明时保留预算并停止后续请求。同一即时原片连续失败三次后保留原件并暂停自动处理。可先用 `dream --dry-run --skip-harvest --no-backfill --retry-held` 预览。明确处理范围和模型费用后，才在正式整理中使用 `--retry-held`。它会放行所有暂停的即时原片，也会处理正常队列。原片是否已消化，以实际任务的晨报为准。

日梦为每批最多提供 60 条活跃记忆候选，紧凑 JSON 数组最多 12,000 个 UTF-8 字节。优先纳入标题命中碎片关键词的条目，再按距碎片发生日一周内的日期接近度和最近更新时间排序。单批预算上限为无项目 60,000、有项目 120,000，按 UTF-8 字节保守估算。

每份核心档案纳入开场摘要或日梦提示词时最多保留 800 个字符。`compact-core` 默认筛选超出 800 字的正文，以 680 字为精简目标。可重复指定 `--file` 强制检查选定档案。独立精简、周梦和月梦都可以在本机模型端点生成待审的整篇替换提案。侧写编辑器实时显示字数，提案页并排展示当前档案和精简后全文，确认或编辑后可替换。

Windows 上用 `scripts/register_dream_task.ps1 -Action Register -DryRun` 预览四个本地任务。确认数据仓和模型配置后，去掉 `-DryRun` 完成注册，可用 `-Action Status` 查看状态。周、月时刻可用 `-WeeklyDay`、`-WeeklyTime`、`-MonthlyDay` 和 `-MonthlyTime` 自定义。默认按 Windows 本地时间触发。

| 计划任务 | 默认节奏 |
| --- | --- |
| 会话收割 | 每天 00:00、09:00、12:00、15:00、18:00、21:00 |
| 日梦 | 每天 01:00 |
| 周梦 | 每周六 13:00 |
| 月梦 | 每月 20 日 15:00 |

三类做梦任务允许错过触发后补跑和失败重试。工作台的「晨报」可阅读晨报、周报和月报，首页节点标出最新报告类型。月报的低活跃项目只供人工评估。可选的 `[publish]` 设置控制是否更新客户端开场快照。

### 接入微信聊天记录（可选）

电脑里导出的微信聊天记录也能接入：Windows 微信 4.x 首选开源便携的 Moect 2.0.0（`mofan6/Moect`）批量快速导出，系统会自动识别其 `c*.js` 消息分片并跳过 `resource-report.jsonl` 等辅助文件，也兼容 WeFlow、MemoTrace 和手动 TXT。把导出目录放在本地私有路径，在 `config.toml` 的 `[harvest.wechat]` 里配置白名单，只收指定工作对接人和高频熟人，其他人自动跳过，入箱前脱敏。之后执行 `personal-memory harvest --sources wechat` 即可导入并立即可搜，覆盖重导按消息指纹自动去重，夜间做梦再自动沉淀工作进展与个人表达习惯。详见[微信聊天记录接入指南](docs/微信聊天记录接入指南.md)。

开场快照由 `[publish]` 下的 `snapshot_mode` 控制。省略时沿用 `"full"`，包含核心摘要、活跃项目印象和近期要事。示例配置选用 `"core"`，只保留核心摘要与待审数量，项目和近期事件按需查。`"light"` 进一步移出个人背景和决策方式，适合隔离对照，在虚构题里出现过漏用条件的情况。三档均保留待审数量。切换只影响后续同步的静态内容，不会修改记忆正文。

先在隔离配置中用 `personal-memory --config demo.toml publish-snapshot --dry-run --force --json` 核对模式与篇幅。`--force` 允许在同步关闭时预览，`--dry-run` 阻止写入客户端文件。`full` 预览会同步索引，精简版直接读核心档案及提案数。[检索、开场对照、复现步骤和效果边界](docs/L1-检索与开场实验验收.md)

真实客户端验收前，先把 `SandboxRoot`、`MemoryRepo` 和四种会话来源都放在一个全新的临时根目录中，再运行 `scripts/check_acceptance_isolation.py`。它会拒绝正式记忆仓、正式客户端配置、外部日志目录、日梦、发布同步和外部向量后端，检查只读且不会启动客户端。只有输出 `"passed": true` 才能继续使用这个沙箱 profile，隔离检查不能替代真实自然使用验收。

```powershell
.\.venv\Scripts\python.exe -I -B scripts/check_acceptance_isolation.py `
  --sandbox-root "<scratch>\profile" `
  --config "<scratch>\profile\memory\config.toml" `
  --memory-repo "<scratch>\profile\memory"
```

### 5. 可选：启用语义检索

默认关闭，无需安装向量依赖。使用本地后端时，在源码仓运行 `python -m pip install -e ".[embed]"`。参考配置模板启用 `[embedding]`，然后运行 `personal-memory embed` 构建索引。默认使用 FastEmbed 内置的中文模型 `BAAI/bge-small-zh-v1.5`（512 维）。首次使用可能下载模型文件，默认保存在 `~/.cache/personal-memory/fastembed`，不使用系统临时目录；可通过 `cache_dir` 覆盖。已有配置若明确填写了旧模型，不会自动改写；如需切换，请修改配置后再次运行 `personal-memory embed`，`--force` 可重新计算全部文档向量。

使用 OpenAI 兼容向量服务不需要安装可选依赖；配置地址须使用 HTTPS 或本机回环 HTTP。服务会收到脱敏后的待嵌入文本与查询，脱敏不等于匿名化。数据须留在本机时，不要配置远程服务。没有可用向量或后端失败时，继续使用原有全文检索。

本地模型已经缓存且启用语义检索时，通过 MCP 新增和更正记忆、在工作台更正记忆，都会在文字落盘后单独更新这张卡的向量。回执中 `embedding_status` 为 `ready` 表示已可用，`queued` 表示后台处理中，`deferred` 表示等待后续常规同步，`skipped` 表示跳过。不会为此下载新模型或调用远程向量服务。关闭向量时沿用原回执。

### 6. 按接下来要做的决定找记忆

例如用户说“明天要寄一批新茶，帮我列清单”。助手可以在回答前调用一次已有的搜索工具。

```python
memory_search(query="明天要寄一批新茶，帮我列清单", next_step="以前寄茶叶对包装防潮有什么要求")
```

原问题和下一步的线索分别检索。没有把握时可以返回空列表，最多给出三条待核依据。涉及特定人时用 `subject` 限定对象。核对原意可调用 `memory_read`，本次明说的要求优先。省略 `next_step` 和 `subject` 即沿用普通搜索。

这个入口需要支持新版工具参数的 MCP 客户端发起调用，服务端无法看见未发给它的对话。已启动的 Stdio 会话重新连接后才能读取新工具说明。详见[检索与开场验收](docs/L1-检索与开场实验验收.md)。

另有[条件偏好实验](docs/L2-条件偏好与多轮会话实验.md)，可用虚构案例回放常态、条件例外、阶段结束和本次改口。实验脚本只读指定目录，未接入开场、MCP 调用或后台整理。

[多轮偏好实验](docs/L2-条件偏好与多轮会话实验.md)在内存中按任务和事项保存本人的临时要求与已排除的历史选项。调用方标明追问、换任务和结束，换任务或结束后清空状态。[只读主链路](docs/从长期记忆到外置大脑-认知建模与验证路线.md)把当轮判断交给答复者，尚未接入日常客户端。

简单任务、依据已充分的任务直接完成。搜索摘要有歧义、出现冲突或重要条件需要原话时才补读。主动入箱的明确变更可以在整理前被找到，以 `source_kind=explicit_note` 标明，仍需核实。已知要更正哪张旧卡时，经当次授权优先用 `memory_correct` 保留替代关系。临时选择只适用于本次。

### 从项目找到沟通记录

例如 `memory_search(query="交付样板", project="星桥展馆")`。即使 `hits` 为空，也请查看可选的 `related_context`。项目开场先排好正式决定，再用剩余预算补充近 14 天的沟通，最多两条，每个会话一条。明确搜索主题时也能找到较早的记录，带 `historical=true`。已认领的工作沟通只存一张卡，仍可用 `project="wechat-work"` 按来源查找。

用 `subject="林岚"` 查询「参与项目」时，`participant_only` 仅说明这张卡涉及该名字。同名可能是不同人，`verify_context` 也要核对原句和日期。`memory_read` 在原有 `links` 之外可返回 `entities`，其中 `conversations[].id` 可以直接补读沟通卡。关联仅查一跳，不授予操作权限。

## MCP 工具速查

| 工具 | 用途 |
| --- | --- |
| `memory_bootstrap` | 返回核心摘要、当前项目和有效决定。已有静态快照时，用 `project_only=True` 按 `project` 或 `cwd` 补项目上下文。即使没有活跃项目卡，也会查询同项目情景决定。 |
| `memory_search` | 搜索活跃记忆，支持按项目和层级筛选。结果含 `matched_excerpt`、`match_offset`、`match_reason`、`updated_at`，片段受响应预算约束。 |
| `memory_read` | 按 ID 或仓内相对路径分页阅读。用 `offset=match_offset` 定位，或用 `next_offset` 续读。默认只读归档，仅在 SQLite 记访问。显式传 `restore=True` 才迁回活跃库。 |
| `memory_write` | 写入收件箱、情景或项目卡。核心写入转为提案，临时事项可传 `valid_until`。 |
| `memory_deep_recall` | 检索冷库，可用 `project` 按项目归属筛选。 |
| `memory_correct` | 归档或替代指定非核心记忆。可传新标题，省略时按新正文生成。更正活跃项目卡时原地留史，更正情景时继承有效期和关联，通过旧卡号追溯原始依据。 |
| `memory_proposals` | 只接受 `action="list"`，列出待审提案。要编辑、批准或拒绝，请在本机工作台处理。 |

项目筛选优先匹配完整名称，短名无精确归属时兼容旧 slug。活跃检索与开场可沿项目别名找到主卡，也可按原项目召回带 `source_projects` 的月梦合并情景。

## 常用 CLI

| 命令 | 用途 |
| --- | --- |
| `init` / `doctor` | 初始化独立仓库及索引，或检查依赖、配置和索引是否健康。 |
| `serve` / `ui` | 启动 Stdio MCP 或本机工作台。 |
| `search "关键词" --json` | 检索活跃记忆，加 `--archive` 搜索冷库。 |
| `rebuild-index` | 从 Markdown 重建全文索引和关联。 |
| `embed [--force]` | 启用向量功能后，增量构建向量缓存；`--force` 重新计算全部。 |
| `harvest` / `dream` / `weekly-dream` / `monthly-dream` | 分别执行会话收割、日梦、周梦和月梦。先用 `--dry-run` 预览。 |
| `compact-core` | 为超出开场预算的核心档案生成整篇替换提案。`--dry-run` 只预览筛选结果。 |
| `publish-snapshot --dry-run` | 预览客户端开场快照的同步。加 `--json` 可查看模式和包含标记的快照估算长度。 |
| `repair-preview` | 列出历史日梦断句候选，可选比对原片。 |

### 只读核对历史断句

以下命令使用虚构数据仓路径和候选 ID。`--repo` 放在子命令前。

```text
personal-memory --repo "./example-memory" repair-preview
personal-memory --repo "./example-memory" repair-preview --compare --json
personal-memory --repo "./example-memory" repair-preview --show mem_20260101_112233
```

默认只列出仍活跃且未过期的日梦情景候选，筛选正文为 399 或 400 字且末尾缺少句末标点的卡片。命中筛选条件只代表值得核对。`--compare` 比对 `inbox/processed/` 原片，`--show CARD_ID` 比对指定候选并在有证据或线索时显示短脱敏摘录，`--json` 输出结构化结果。

精确证据需要卡尾与明确的用户原话唯一重合，且断点后还有文字。有 `source_ids` 时只在声明的原片中定位断点。无来源的旧卡可按具体文字重合核对。较弱的短语重合仅作人工线索，是否补充正文由人工判断。此命令绝不自动写回。

## 安全与隐私

- 代码仓可以公开，数据仓默认应保持私有。原始碎片、记忆、晨报、提案以及 Git 历史均可能包含隐私。公开截图使用独立的虚构示例仓。
- 收割和模型请求会脱敏常见凭据。脱敏是补充措施，开启前仍应检查会话范围；个人信息、客户内容和非标准密钥需要自行排除。
- 远程模型会接收脱敏后的提示词和上下文。希望数据留在本机时，使用本机模型或保持做梦关闭。自动快照同步会写入客户端规则文件，默认关闭。
- 工作台只监听回环地址，面向当前用户的可信本机环境。不要通过反向代理将写入接口暴露到网络。操作权限始终以当前会话和明确的人工授权为准。

## 开发与贡献

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\pytest.exe -v
```

问题报告请提供最小复现、Python 和平台版本，示例数据使用虚构内容。涉及配置、数据格式、索引或客户端行为的改动，请同步更新配置模板、技术文档和对应测试。

## 许可证

[MIT License](LICENSE) © 2026 sterben-s
