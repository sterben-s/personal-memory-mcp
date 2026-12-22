"""个人记忆仓管理、检索和 Stdio 服务的命令行入口。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import subprocess
import sys
from contextlib import closing, redirect_stdout
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from pathlib import Path

from personal_memory.config import DEFAULT_MEMORY_REPO, AppConfig, load_config


def _date_argument(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("日期须为有效的 YYYY-MM-DD。")


def _parser() -> argparse.ArgumentParser:
    """声明命令行子命令及各自的参数。"""
    parser = argparse.ArgumentParser(prog="personal-memory", description="管理本地跨客户端记忆仓。")
    parser.add_argument("--config", help="指定配置 TOML 文件")
    parser.add_argument("--repo", help="覆盖记忆仓目录")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="初始化记忆仓和全文索引")
    init.add_argument("--no-git", action="store_true", help="跳过 Git 初始化和快照")
    commands.add_parser("serve", help="启动 Stdio MCP 服务")
    commands.add_parser("rebuild-index", help="从 Markdown 重新构建全文索引")
    embed = commands.add_parser("embed", help="构建或增量补齐文档向量索引")
    embed.add_argument("--force", action="store_true", help="重新计算全部文档向量")
    embed.add_argument("--json", action="store_true", help="输出 JSON")
    search = commands.add_parser("search", help="检索记忆摘要")
    search.add_argument("query", help="查询文本")
    search.add_argument("--top-k", type=int, help="最多返回的条数，默认使用配置值")
    search.add_argument("--project", default="", help="提高同项目结果的排序权重")
    search.add_argument("--archive", action="store_true", help="仅检索冷层归档")
    search.add_argument("--json", action="store_true", help="输出 JSON")
    commands.add_parser("doctor", help="只读检查本机依赖、配置和索引")
    telemetry = commands.add_parser("telemetry", help="查看本地 MCP 调用体检")
    telemetry.add_argument("--days", type=int, default=7, help="统计最近多少天，默认 7")
    telemetry.add_argument("--recent", type=int, default=10, help="显示最近多少次调用，默认 10，0 表示不显示")
    telemetry.add_argument("--json", action="store_true", help="输出 JSON")
    ui = commands.add_parser("ui", help="按需启动仅监听本机的 Web 控制台")
    ui.add_argument("--host", default="127.0.0.1", help="监听地址：127.0.0.1、localhost 或 ::1")
    ui.add_argument("--port", type=int, default=3789, help="监听端口（默认 3789）")
    ui.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    harvest = commands.add_parser("harvest", help="增量收割并脱敏本地会话")
    harvest.add_argument("--dry-run", action="store_true", help="只预览收割统计")
    harvest.add_argument("--sources", help="逗号分隔的来源：antigravity,claude-code,claude-cowork,codex,wechat")
    harvest.add_argument("--since-days", type=int, help="仅收割近 N 天的日志，旧日志保留待回溯")
    harvest.add_argument("--backfill-days", type=int, default=14, help="超过 N 天的碎片进入独立回溯队列")
    harvest.add_argument("--json", action="store_true", help="输出 JSON")
    audit = commands.add_parser("wechat-audit", help="只读核对白名单、导出身份和存量微信元数据")
    audit.add_argument("--json", action="store_true", help="输出脱敏 JSON 统计")
    migrate = commands.add_parser("migrate-wechat-meta", allow_abbrev=False, help="分批补齐微信元数据，默认只读预演")
    migrate.add_argument("--apply", action="store_true", help="持锁写入，回滚也须显式指定")
    migrate.add_argument("--scope", choices=("pending", "backfill", "all"), default="pending", help="原片队列，默认 pending")
    migrate.add_argument("--limit", type=int, help="本批最多变更的文件数，须为正整数")
    migrate.add_argument("--allow-project-move", action="store_true", help="允许原片在工作和私人微信容器间切换")
    migrate.add_argument("--include-processed", action="store_true", help="同时补齐已处理原片，保留原目录")
    migrate.add_argument("--include-episodic", action="store_true", help="同时补齐来源完整、无旧关联的单会话情景卡")
    migrate.add_argument("--rollback", metavar="MANIFEST", help="按私仓 logs 中的批次清单安全回滚，默认预演")
    migrate.add_argument("--json", action="store_true", help="输出脱敏 JSON 统计")
    dream = commands.add_parser("dream", help="提纯和沉降记忆")
    dream.add_argument("--dry-run", action="store_true", help="只预览，无模型调用或文件写入")
    dream.add_argument("--skip-harvest", action="store_true", help="跳过日志收割")
    dream.add_argument("--skip-llm", action="store_true", help="跳过模型提炼")
    dream.add_argument("--retry-held", action="store_true", help="本轮重新尝试因连续失败暂停的即时原片")
    dream.add_argument("--retry-hash", dest="retry_hashes", action="append", default=[], metavar="SHA256",
                       help="本轮单片重试指定原片摘要，可重复指定")
    dream.add_argument("--no-backfill", action="store_true", help="本轮不消化历史回溯队列")
    dream.add_argument("--backfill-days", type=int, default=None, help="本轮最多按完整自然日倒序回溯的天数（0 表示不限，默认读配置）")
    dream.add_argument("--wait-lock", type=float, default=0.0, help="遇锁时最多等待秒数，默认 0 不等待")
    dream.add_argument("--json", action="store_true", help="输出 JSON")
    repair = commands.add_parser("repair-preview", help="只读核对日梦历史断句候选")
    repair.add_argument("--compare", action="store_true", help="在 inbox/processed 中比对候选来源")
    repair.add_argument("--show", metavar="CARD_ID", help="比对指定候选，并显示该卡的短脱敏片段")
    repair.add_argument("--json", action="store_true", help="输出 JSON")
    edges = commands.add_parser("repair-entity-links", help="比对 Markdown 与 SQLite 实体边投影")
    edges.add_argument("--apply", action="store_true", help="持锁复核并修复差异，默认只读")
    edges.add_argument("--json", action="store_true", help="输出 JSON 统计")
    for command, default_days, description in (
        ("weekly-dream", 7, "收拢跨天情景与项目分身，生成周梦复盘"),
        ("monthly-dream", 30, "整合跨周情景，盘点项目与核心档案，生成月报"),
    ):
        periodic = commands.add_parser(command, help=description)
        periodic.add_argument("--days", type=int, default=default_days, help=f"纳入已结束的自然日，默认 {default_days} 天")
        periodic.add_argument("--end-date", type=_date_argument, metavar="YYYY-MM-DD", help="固定窗口的最后一天，默认昨天")
        periodic.add_argument("--report-only", action="store_true", help="只生成独立复盘报告，无记忆整合或快照")
        periodic.add_argument("--dry-run", action="store_true", help="只统计输入规模，不调用模型或写盘")
        periodic.add_argument("--wait-lock", type=float, default=0, help="遇锁最多等待的秒数，默认 0")
        periodic.add_argument("--json", action="store_true", help="输出 JSON")
    compact = commands.add_parser("compact-core", help="为核心档案生成待审的整篇精简替换提案")
    compact.add_argument("--file", action="append", help="强制检查指定核心文件，可重复指定")
    compact.add_argument("--threshold", type=int, help="筛选阈值，默认 800 字")
    compact.add_argument("--target-chars", type=int, help="建议正文的目标字数，默认 680 字")
    compact.add_argument("--dry-run", action="store_true", help="只预览筛选结果，不请求模型或写盘")
    compact.add_argument("--wait-lock", type=float, default=0, help="遇锁最多等待的秒数，默认 0")
    compact.add_argument("--json", action="store_true", help="输出 JSON")
    pub = commands.add_parser("publish-snapshot", help="将当前开场个人记忆快照同步至三端全局规则")
    pub.add_argument("--dry-run", action="store_true", help="只预览拟更新目标，不写入文件")
    pub.add_argument("--force", action="store_true", help="忽略 publish.enabled 开关强制发布")
    pub.add_argument("--json", action="store_true", help="输出 JSON")
    return parser


def _show_search(cfg: AppConfig, args: argparse.Namespace) -> None:
    """以 JSON 或终端可读的形式展示检索摘要。"""
    from personal_memory.mcp_server.tools import search_response

    result = search_response(cfg, args.query, args.top_k, project=args.project, only_archive=args.archive)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        return
    print(f"{result['total_returned']} 条匹配" if result["hits"] else "未返回匹配记忆。")
    for hit in result["hits"]:
        print(f"- {hit['title']} [{hit['tier']}] · {hit['rel_path']}（{hit['id']}）")
        if hit["snippet"]:
            print(f"  {hit['snippet']}")
    if args.archive:
        print(result["hint"])
    if result["budget_truncated"]:
        print("响应已按配置预算截断。")


def telemetry_health(cfg: AppConfig) -> dict:
    """CLI 与工作台共用只读摘要，兼容尚未提供健康查询的版本。"""
    fields = dict(state="unknown", loaded_version="", last_seen_at="", started_at="", repo_fingerprint="",
                  last_flush_at="", call_count=0, queued_count=0, dropped_count=0, error_count=0, last_error_code="")
    try:
        from personal_memory.mcp_server.telemetry import read_telemetry_health

        result = read_telemetry_health(cfg)
        return {key: result.get(key, default) for key, default in fields.items()}
    except (ImportError, OSError, sqlite3.Error, RuntimeError, ValueError, TypeError, AttributeError):
        return fields


def _print_telemetry_health(cfg: AppConfig) -> None:
    health = telemetry_health(cfg)
    label = {"uninitialized": "未初始化", "started_no_calls": "已启动无调用", "active": "活跃",
             "flush_error": "刷新异常"}.get(health["state"], "未知")
    print(f"黑匣子健康状态 · {label} · 加载版本 {health['loaded_version'] or '未知'} · "
          f"最近见过 {health['last_seen_at'] or '未知'} · 仓指纹 {health['repo_fingerprint'] or '未知'}")
    print(f"  启动 {health['started_at'] or '未知'} · 最近刷新 {health['last_flush_at'] or '未知'} · "
          f"排队 {health['queued_count']} · 丢弃 {health['dropped_count']} · 错误 {health['error_count']}"
          + (f"（{health['last_error_code']}）" if health['last_error_code'] else ""))


def _print_wechat_health(cfg: AppConfig) -> None:
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    health = read_wechat_sync_health(cfg)
    label = {"disabled": "未启用", "never_run": "暂无运行记录", "ok": "正常", "stale_hint": "新鲜度提示",
             "pending_harvest": "待收割", "auth_required": "待授权", "no_whitelist_match": "名单未匹配",
             "error": "异常"}[health["state"]]
    print(f"微信同步 · {label}" + (f" · {health['hint']}" if health["hint"] else ""))
    if health["last_attempt_at"]:
        print(f"  尝试 {health['last_attempt_at']} · 连接 {health['last_connected_at'] or '未知'} · "
              f"源端最新消息 {health['source_latest_message_at'] or '未知'} · "
              f"快照刷新 {health['source_snapshot_refreshed_at'] or '未知'}")
        print(f"  最近拉到新增 {health['last_new_message_at'] or '未知'} · 收割 {health['last_harvest_at'] or '未知'} · "
              f"待收割 {'是' if health['pending_harvest'] else '否'}")


def _show_telemetry(cfg: AppConfig, args: argparse.Namespace) -> int:
    """打印本地观测报告。"""
    from personal_memory.mcp_server.telemetry import summarize_telemetry

    report = summarize_telemetry(cfg, days=args.days, recent=args.recent)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
        return 0
    _print_telemetry_health(cfg)
    print(f"MCP 调用体检 · 最近 {report['days']} 天（北京时间）")
    print(f"调用 {report['total_calls']} 次 · 错误 {report['error_calls']} 次 · "
          f"预算截断 {report['budget_truncated_count']} 次")
    print(f"检索空命中 {report['search_zero_hit_count']} 次（{report['search_zero_hit_rate']:.1%}）")
    latency = report["latency_ms"]
    print(f"耗时（毫秒） · P50 {latency['p50']:.1f} · P95 {latency['p95']:.1f} · "
          f"最长 {latency['max']:.1f} · 平均 {latency['avg']:.1f}")
    bursts = report["burst_windows"]
    print(f"60 秒突刺（至少 5 次调用） · {bursts['count']} 段 · 单窗最高 {bursts['max_calls']} 次")
    if report["by_tool"]:
        print("工具调用")
        for tool, stats in report["by_tool"].items():
            print(f"  {tool} · {stats['count']} 次 · 平均 {stats['avg_latency_ms']:.1f} 毫秒")
        modes = "，".join(f"{mode} {count} 次" for mode, count in report["by_mode"].items())
        print(f"调用模式 · {modes}")
        projects = report["by_project"]
        top = [(name, count) for name, count in projects.items() if name][:10]
        print("项目分布 · " + "，".join(f"{name} {count} 次" for name, count in [*top, ("未指定", projects.get("", 0))]))
    if report["recent_calls"]:
        print("最近调用")
        for call in report["recent_calls"]:
            status = " · 错误" if call["is_error"] else ""
            preview = f" · {call['query_preview']}" if call["query_preview"] else ""
            print(f"  {call['called_at'][:19].replace('T', ' ')} · {call['mode']} · "
                  f"{call['project'] or '未指定'} · {call['latency_ms']:.1f} 毫秒 · "
                  f"命中 {call['hit_count']} 条{status}{preview}")
    return 0


def _config_path(args: argparse.Namespace) -> tuple[Path, bool]:
    """定位与配置加载器优先级相同的配置候选文件。"""
    specified = args.config or os.environ.get("PERSONAL_MEMORY_CONFIG")
    if specified:
        return Path(os.path.expandvars(specified)).expanduser(), True
    repo = args.repo or os.environ.get("PERSONAL_MEMORY_REPO")
    root = Path(os.path.expandvars(repo)).expanduser() if repo else DEFAULT_MEMORY_REPO
    return root / "config.toml", False


def _index_health(cfg: AppConfig) -> tuple[bool, str]:
    """从已检查点的只读快照核对 Markdown 哈希、主表及双路索引。"""
    from personal_memory.storage.markdown_io import parse_markdown_file
    from personal_memory.storage.repo import iter_indexable_files

    db = cfg.db_path
    if not db.is_file():
        return False, "索引缺失，可运行 rebuild-index。"
    wal = db.with_name(db.name + "-wal")
    if wal.exists() and wal.stat().st_size > 32:
        # immutable 模式无任何辅助文件写入，也不保证读取未检查点的 WAL 内容。
        return False, "索引有活动 WAL，关闭其他记忆进程后可重新检查。"
    try:
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
            if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                return False, "SQLite 完整性检查未通过。"
            rows = conn.execute("SELECT id, rel_path, content_sha256 FROM documents").fetchall()
            doc_ids = sorted(row[0] for row in rows)
            for table in ("documents_fts", "documents_trigram"):
                indexed = conn.execute(f"SELECT doc_id FROM {table} ORDER BY doc_id").fetchall()
                if indexed != [(doc_id,) for doc_id in doc_ids]:
                    return False, "主表和全文索引条目不一致，可运行 rebuild-index。"
        files = set()
        for path, rel_path, bucket in iter_indexable_files(cfg.memory_repo):
            doc, digest = parse_markdown_file(path, rel_path, bucket)
            files.add((doc.id, rel_path, digest))
    except (OSError, ValueError, sqlite3.Error):
        return False, "无法完成索引和源文件的只读检查。"
    if files != set(rows):
        return False, "索引和 Markdown 内容不一致，可运行 rebuild-index。"
    return True, f"索引与 Markdown 一致，共 {len(rows)} 条。"


def _doctor(args: argparse.Namespace) -> int:
    """检查依赖和本地状态，只报告密钥配置与否。"""
    python_ok = sys.version_info >= (3, 12)
    print(f"Python {sys.version.split()[0]} · {'可用' if python_ok else '需 3.12 或更新版本'}")
    healthy = python_ok
    try:
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE VIRTUAL TABLE test_fts USING fts5(body, tokenize='trigram')")
        print(f"SQLite {sqlite3.sqlite_version} · FTS5 / trigram 可用")
    except sqlite3.Error:
        print(f"SQLite {sqlite3.sqlite_version} · FTS5 / trigram 不可用")
        healthy = False
    dependencies = {}
    for package in ("mcp", "jieba", "PyYAML"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            healthy = False
        print(f"{package} · {dependencies.get(package, '未安装')}")

    config, specified = _config_path(args)
    if config.is_file():
        print("配置文件 · 存在")
    else:
        print("配置文件 · 缺失，使用内置配置")
        healthy = healthy and not specified
    try:
        cfg = load_config(args.config, args.repo)
    except (OSError, TypeError, ValueError, AttributeError):
        print("配置无法加载。", file=sys.stderr)
        return 1
    key_file = cfg.dream.api_key_file
    configured = bool(os.environ.get(cfg.dream.api_key_env, "").strip())
    if not configured and key_file.is_file():
        configured = key_file.stat().st_size > 0
    print(f"做梦 API 密钥 · {'已配置' if configured else '未配置'}")
    _print_telemetry_health(cfg)
    _print_wechat_health(cfg)
    if not cfg.memory_repo.is_dir():
        print("数据仓 · 缺失")
        return 1
    print("数据仓 · 存在")
    if "PyYAML" not in dependencies:
        print("索引 · 缺少 PyYAML，无法检查 Markdown 一致性。")
        return 1
    index_ok, detail = _index_health(cfg)
    print(detail)
    return 0 if healthy and index_ok else 1


def _redact_preview(value):
    """在 CLI 输出边界再过滤预览中的文本字段，保留原有 JSON 结构。"""
    from personal_memory.harvest.redactor import redact_text

    if isinstance(value, str):
        return redact_text(value)[0]
    if isinstance(value, list):
        return [_redact_preview(item) for item in value]
    if isinstance(value, dict):
        return {_redact_preview(key): _redact_preview(item) for key, item in value.items()}
    return value


def _run_phase2(cfg: AppConfig, args: argparse.Namespace) -> int:
    """执行本地收割或做梦，并把结构化状态转换为 CLI 退出码。"""
    if args.command == "harvest":
        from personal_memory.harvest import DEFAULT_SOURCES, run_harvest

        sources = None
        if args.sources is not None:
            names = {part.strip().lower() for part in args.sources.split(",")}
            known = {source.source_agent for source in DEFAULT_SOURCES}
            if unknown := names - known:
                raise ValueError(f"未知的收割来源：{', '.join(sorted(unknown)) or '空值'}")
            sources = [source for source in DEFAULT_SOURCES if source.source_agent in names]
        report = run_harvest(cfg, dry_run=args.dry_run, sources=sources,
                             since_days=args.since_days, backfill_days=args.backfill_days)
    else:
        from personal_memory.dream import run_dream

        options: dict[str, object] = {}
        if args.retry_held:
            options["retry_held"] = True
        if args.retry_hashes and "retry_hashes" in signature(run_dream).parameters:
            options["retry_hashes"] = args.retry_hashes
        if args.no_backfill:
            options["include_backfill"] = False
        if args.backfill_days is not None:
            options["backfill_days"] = args.backfill_days
        if args.wait_lock:
            options["wait_lock_seconds"] = args.wait_lock
        report = run_dream(cfg, dry_run=args.dry_run, skip_harvest=args.skip_harvest, skip_llm=args.skip_llm, **options)
        if args.dry_run:
            report = _redact_preview(report)
    status = report["status"]
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        summary = f"{args.command} · {status} · 收割碎片 {report['harvested_count']}"
        if args.command == "harvest" and report.get("indexed"):
            summary += " · 已建立全文索引，可搜索"
        print(summary)
        if args.command == "dream" and args.dry_run:
            for preview in report.get("preview", []):
                print(f"脱敏 Prompt 预览 · {json.dumps(preview, ensure_ascii=False)}")
        if message := report.get("error_message"):
            print(message, file=sys.stderr)
        if path := report.get("report_path"):
            print(f"晨报 · {path}")
    if args.command == "harvest" and report.get("errors"):
        return 1
    if args.command == "dream" and args.dry_run:
        return 0 if status == "dry_run" and not report.get("error_message") else 1
    if args.command == "dream":
        # 夜间做梦最终仍被锁跳过时返回非 0，确保 Windows 计划任务按重试策略接力执行。
        return 0 if status in ("success", "partial", "dry_run") else 1
    return 0 if status in ("success", "partial", "dry_run", "locked") else 1


def _run_periodic(cfg: AppConfig, args: argparse.Namespace) -> int:
    """输出周梦或月梦的预览规模及实际整合结果。"""
    if args.command == "monthly-dream":
        from personal_memory.dream.monthly import run_monthly_dream

        run, label, report_label = run_monthly_dream, "月梦", "月报"
    else:
        from personal_memory.dream.weekly import run_weekly_dream

        run, label, report_label = run_weekly_dream, "周梦", "周报"
    options = {}
    if args.end_date is not None:
        options["end_date"] = args.end_date
    if args.report_only:
        options["report_only"] = True
    result = run(cfg, days=args.days, dry_run=args.dry_run, wait_lock_seconds=args.wait_lock, **options)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"{label} · {result['status']} · {result['window_start']} 至 {result['window_end']}")
        if args.dry_run and (preview := result["preview"]):
            batches = preview["episodic_batches"]
            print(f"每日日志 {preview['daily']} 篇 · 项目 {preview['projects']} 张 · 核心 {preview['confirmed_core']} 篇 · "
                  f"活跃情景 {preview['active_episodic']} 张")
            print(f"情景 {len(batches)} 批，最大估算 {max((b['input_tokens'] for b in batches), default=0):,} token · "
                  f"全景估算 {preview['overview_input_tokens']:,} token，含 {preview['episodic_summaries']} 条情景摘要")
            if preview['overview_clipped']:
                print("部分日志或项目正文因全景预算采用首尾节选。")
        if path := result["report_path"]:
            print(f"{report_label} · {path}")
        for issue in result["issues"]:
            print(issue, file=sys.stderr)
    return 0 if result["status"] in ("success", "partial", "dry_run") else 1


def _repair_entity_links(cfg: AppConfig, args: argparse.Namespace) -> int:
    from personal_memory.dream.lock import DreamLockError
    from personal_memory.index.indexer import audit_entity_links, repair_entity_links

    try:
        result = repair_entity_links(cfg) if args.apply else audit_entity_links(cfg)
    except DreamLockError:
        print("实体边修复未开始，已有其他任务持锁。", file=sys.stderr)
        return 1
    except (sqlite3.Error, OSError, ValueError):
        print("实体边核对未完成，请检查 SQLite 索引和记忆仓。", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"实体边 · 扫描 {result['scanned']} 篇 · 差异 {result['different']} 篇 · "
              f"缺失 {result['missing']} 条 · 多余 {result['extra']} 条 · "
              f"修复 {result['repaired']} 篇 · 跳过 {result['skipped']} 篇")
        for kind, counts in result["by_kind"].items():
            print(f"{kind} · 缺失 {counts['missing']} 条 · 多余 {counts['extra']} 条")
    return 0


def _repair_preview(args: argparse.Namespace) -> int:
    """Run the Markdown-only command before the configuration and service paths."""
    try:
        from personal_memory.dream.repair_preview import build_repair_preview

        specified = args.repo or os.environ.get("PERSONAL_MEMORY_REPO")
        repo = Path(os.path.expandvars(specified)).expanduser() if specified else DEFAULT_MEMORY_REPO
        result = build_repair_preview(repo, compare=args.compare, show=args.show)
    except (ImportError, OSError, RuntimeError, ValueError):
        print("断句核对未完成。请检查本地数据仓路径、读取权限和候选卡 ID。", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return 0
    print(f"断句候选 {result['candidate_count']} 张 · 优先 {result['priority_count']} 张")
    if result["unreadable_cards"] or result["unreadable_sources"]:
        print(f"无法读取或解析 · 情景卡 {result['unreadable_cards']} 张 · 原片 {result['unreadable_sources']} 份")
    for row in result["candidates"]:
        priority = f" · 优先词 {'、'.join(row['priority_terms'])}" if row["priority_terms"] else ""
        print(f"- {row['card_id']} · {row['body_chars']} 字、无句末标点{priority} · {row['detail']}")
        if source := row.get("source"):
            provenance = "来源 ID" if row["method"] == "source_ids" else "具体文字重合"
            print(f"  {provenance} · {source['id']} 第 {source['line']} 行 · 重合 {source['overlap_chars']} 字")
            print(f"  {row['suggestion']}")
        if snippet := row.get("snippet"):
            print(f"  脱敏片段 · {snippet}")
        if manual := row.get("manual_review"):
            ambiguity = " · 多义，有多处候选位置" if manual["ambiguous"] else ""
            print(f"  人工核对线索{ambiguity} · {manual['notice']}")
            for clue in manual["clues"]:
                print(f"    {clue['id']} 第 {clue['line']} 行")
                if excerpt := clue.get("snippet"):
                    print(f"    脱敏摘录 · {excerpt}")
    return 0


def _wechat_meta(args: argparse.Namespace) -> int:
    import csv

    from personal_memory.dream.lock import DreamLockError
    from personal_memory.harvest.wechat_migrate import audit_wechat, migrate_wechat_meta

    try:
        cfg = load_config(args.config, args.repo)
        if args.command == "wechat-audit":
            report = audit_wechat(cfg)
        else:
            report = migrate_wechat_meta(
                cfg, apply=args.apply, scope=args.scope, limit=args.limit, allow_project_move=args.allow_project_move,
                include_processed=args.include_processed, include_episodic=args.include_episodic, rollback=args.rollback,
            )
    except DreamLockError:
        report = {"status": "locked"}
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, sqlite3.Error, csv.Error, subprocess.SubprocessError):
        # 路径、YAML、配置错误可能包含联系人或原文，不能透传异常。
        report = {"status": "error"}
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(f"微信元数据 · {report['status']}")
        if "config" in report:
            print(f"配置错误 {report['config']['errors']} 项 · 告警 {report['config']['warnings']} 项")
            for code, count in report['config']['issues'].items():
                print(f"  {code} × {count}")
        if "identities" in report:
            ids = report['identities']
            print(f"工作 {ids['work']} · 私人 {ids['personal']} · 冲突 {ids['conflict']} · 未匹配 {ids['unmatched']}")
        for area, counts in report.get('documents', {}).items():
            print(f"{area} · 共 {counts['total']} · 缺渠道 {counts['missing_scope']} · 缺会话名 {counts['missing_name']}"
                  f" · 容器差异 {counts['project_mismatch']}")
        if 'planned' in report:
            print(f"计划 {report['planned']} · 已改 {report['changed']} · 容器切换 {report['project_moves']}"
                  f" · 冲突 {report['conflicts']} · 跳过原因 {report.get('skipped', {})}")
        if report.get('manifest'):
            print(f"批次清单 · {report['manifest']}")
    return 0 if report['status'] in ('ok', 'dry_run') else 1


def _ensure_stdio() -> None:
    """在 pythonw.exe 等无控制台句柄环境中将空标准流安全指向空设备，避免 print 报错。"""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """分发命令并返回进程退出码。"""
    _ensure_stdio()
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)

    if args.command in ("wechat-audit", "migrate-wechat-meta"):
        return _wechat_meta(args)
    if args.command == "repair-preview":
        return _repair_preview(args)
    if args.command == "doctor":
        try:
            return _doctor(args)
        except (OSError, ValueError):
            print("体检未能完成，请检查配置与文件访问权限。", file=sys.stderr)
            return 1

    try:
        if args.command == "serve":
            logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
            with redirect_stdout(sys.stderr):
                from personal_memory.mcp_server.server import run_stdio

                cfg = load_config(args.config, args.repo)
            run_stdio(cfg)
        elif args.command == "ui":
            from personal_memory.ui import RequestError, run_ui_server, validate_bind_host

            try:
                validate_bind_host(args.host)
            except RequestError as exc:
                print(f"无法启动控制台：{exc.message}", file=sys.stderr)
                return 2
            cfg = load_config(args.config, args.repo)
            return run_ui_server(cfg, host=args.host, port=args.port, open_browser=not args.no_open)
        else:
            cfg = load_config(args.config, args.repo)
            if args.command == "telemetry":
                return _show_telemetry(cfg, args)
            if args.command in ("harvest", "dream"):
                return _run_phase2(cfg, args)
            if args.command in ("weekly-dream", "monthly-dream"):
                return _run_periodic(cfg, args)
            if args.command == "repair-entity-links":
                return _repair_entity_links(cfg, args)
            if args.command == "compact-core":
                from personal_memory.dream.compact import DEFAULT_TARGET_CHARS, run_core_compaction
                from personal_memory.mcp_server.tools import CORE_SUMMARY_MAX_CHARS

                result = run_core_compaction(
                    cfg, target_files=args.file, threshold_chars=CORE_SUMMARY_MAX_CHARS if args.threshold is None else args.threshold,
                    target_chars=DEFAULT_TARGET_CHARS if args.target_chars is None else args.target_chars,
                    dry_run=args.dry_run, wait_lock_seconds=args.wait_lock,
                )
                if args.json:
                    print(json.dumps(result, ensure_ascii=False))
                else:
                    print(f"核心精简 · {result['status']} · 待审提案 {len(result['proposals'])} 条")
                    for check in result["checks"]:
                        chars = check["body_chars"]
                        note = check.get("reason", "可精简" if args.dry_run else "已生成待审提案")
                        print(f"{check['target_file']} · {chars if chars is not None else '—'} 字 · {note}")
                    for proposal in result["proposals"]:
                        print(f"{proposal['target_file']} · {proposal['current_chars']} → {proposal['suggested_chars']} 字")
                    for issue in result["issues"]:
                        print(issue, file=sys.stderr)
                    if result["git_commit_sha"]:
                        print(f"数据快照 · {result['git_commit_sha']}")
                return 0 if result["status"] in ("success", "dry_run") else 1
            if args.command == "publish-snapshot":
                from personal_memory.storage.publish import publish_memory_snapshot

                result = publish_memory_snapshot(cfg, force=args.force, dry_run=args.dry_run)
                if args.json:
                    print(json.dumps(result, ensure_ascii=False))
                else:
                    print(
                        f"快照发布 · status={result['status']}，更新={len(result['updated'])}，"
                        f"未变={len(result['unchanged'])}，跳过={len(result['skipped'])}"
                    )
                return 0 if result["status"] in ("ok", "dry_run", "disabled") else 1
            if args.command == "embed":
                from personal_memory.index.embeddings import sync_embeddings

                if not cfg.embedding.enabled:
                    print("向量功能未启用，请先设置 embedding.enabled = true。", file=sys.stderr)
                    return 1
                try:
                    stats = sync_embeddings(cfg, force=args.force)
                except Exception as exc:
                    print(f"向量索引构建失败（{type(exc).__name__}），请检查配置、可选依赖或服务状态。", file=sys.stderr)
                    return 1
                if args.json:
                    print(json.dumps(stats, ensure_ascii=False))
                else:
                    print(f"向量索引 · {stats['model']} · 文档 {stats['total_docs']} 篇，"
                          f"新算 {stats['embedded']}，跳过 {stats['skipped']}，移除 {stats['removed']}")
                return 0
            if args.command == "search":
                _show_search(cfg, args)
            else:
                from personal_memory.index import rebuild_index

                if args.command == "init":
                    from personal_memory.storage.repo import init_memory_repo

                    initialized = init_memory_repo(cfg, init_git=not args.no_git)
                    print(f"数据仓 · {initialized['memory_repo']}")
                    print(f"新建文件 · {len(initialized['created_files'])}")
                stats = rebuild_index(cfg)
                print("全文索引 · " + "，".join(f"{key}={value}" for key, value in stats.items()))
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
        print(f"{args.command} 失败 · {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
