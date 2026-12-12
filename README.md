# personal-memory-mcp

把不同 AI 客户端里的项目背景、决策和可复用经验，保存在自己可检索、可编辑的本地 Markdown 数据仓。通过 Stdio MCP 在客户端调用，也可以在「梦境星流」工作台阅读记忆、查看演变脉络和审批提案。

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB) [![MIT License](https://img.shields.io/badge/license-MIT-207247)](LICENSE) ![MCP](https://img.shields.io/badge/protocol-MCP-5B4BA2) ![Local-First](https://img.shields.io/badge/architecture-local--first-245B7C)

![梦境星流工作台首页](docs/assets/home-starlight.jpg)

[详细技术设计](docs/详细技术设计方案.md)

## 为什么做这个项目

换客户端或重开会话时，已经验证过的方案不该从头解释。长期记忆又需要能查证、纠错、归档，并避免把一时的对话当成永久偏好。

- **Markdown 是唯一真相源。** 记忆正文和元数据留在独立数据仓，SQLite 索引可重建。
- **动静分离。** 浏览和检索的访问统计写 SQLite，日常读取不会在 Markdown 或 Git 工作树产生变更。
- **核心记忆由人审批。** 模型可以提出变更。核心档案由你在工作台或客户端确认后更新。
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

在数据仓的 `config.toml` 中参照 [配置模板](config.example.toml) 设置来源、排除规则和模型端点。确认会话目录后将 `[harvest].enabled` 设为 `true`。准备好支持 JSON 响应与用量统计的 OpenAI 兼容端点后，再为 `[dream]` 填入 `base_url`、`model` 并启用。远程端点需要 HTTPS，真实密钥由 `DEEPSEEK_API_KEY` 环境变量或仓外密钥文件提供。周梦、月梦和核心精简仅使用回环端点。

```text
personal-memory harvest --since-days 7 --dry-run
personal-memory dream --dry-run --skip-harvest --no-backfill
personal-memory dream --wait-lock 60 --no-backfill --json
personal-memory weekly-dream --days 7 --dry-run
personal-memory monthly-dream --days 30 --dry-run
personal-memory compact-core --dry-run
```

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

### 5. 可选：启用语义检索

默认关闭，无需安装向量依赖。使用本地后端时，在源码仓运行 `python -m pip install -e ".[embed]"`。参考配置模板启用 `[embedding]`，然后运行 `personal-memory embed` 构建索引。默认使用 FastEmbed 内置的中文模型 `BAAI/bge-small-zh-v1.5`（512 维）。首次使用可能下载模型文件，默认保存在 `~/.cache/personal-memory/fastembed`，不使用系统临时目录；可通过 `cache_dir` 覆盖。已有配置若明确填写了旧模型，不会自动改写；如需切换，请修改配置后再次运行 `personal-memory embed`，`--force` 可重新计算全部文档向量。

使用 OpenAI 兼容向量服务不需要安装可选依赖；配置地址须使用 HTTPS 或本机回环 HTTP。服务会收到脱敏后的待嵌入文本与查询，脱敏不等于匿名化。数据须留在本机时，不要配置远程服务。没有可用向量或后端失败时，继续使用原有全文检索。

## MCP 工具速查

| 工具 | 用途 |
| --- | --- |
| `memory_bootstrap` | 返回核心摘要、当前项目和有效决定。已有静态快照时，用 `project_only=True` 按 `project` 或 `cwd` 补项目上下文。即使没有活跃项目卡，也会查询同项目情景决定。 |
| `memory_search` | 搜索活跃记忆，支持按项目和层级筛选。结果含 `matched_excerpt`、`match_offset`、`match_reason`、`updated_at`，片段受响应预算约束。 |
| `memory_read` | 按 ID 或仓内相对路径分页阅读。用 `offset=match_offset` 定位，或用 `next_offset` 续读。默认只读归档，仅在 SQLite 记访问。显式传 `restore=True` 才迁回活跃库。 |
| `memory_write` | 写入收件箱、情景或项目卡。核心写入转为提案，临时事项可传 `valid_until`。 |
| `memory_deep_recall` | 检索冷库，可用 `project` 按项目归属筛选。 |
| `memory_correct` | 归档或替代指定非核心记忆。更正活跃项目卡时原地留史，更正情景时继承有效期和关联。 |
| `memory_proposals` | 列出提案，经人工授权后批准或拒绝。批准追加和整篇替换均走限定路径快照，并返回按配置同步客户端快照的结果。 |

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
| `publish-snapshot --dry-run` | 预览客户端开场快照的同步。 |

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
