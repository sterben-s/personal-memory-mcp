"""T3 验证访问统计与 Git 跟踪的 Markdown 完全分离。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from personal_memory.config import AppConfig, PublishConfig
from personal_memory.index import get_access_stats, open_db
from personal_memory.mcp_server.tools import memory_correct, memory_proposals, memory_read, memory_write
from personal_memory.storage import git_ops
from personal_memory.storage.git_ops import (
    GitSnapshotConflictError, ensure_git_repo, git_commit_paths, git_status_porcelain, git_worktree_status, run_git,
)
from personal_memory.storage.repo import append_core_proposal, init_memory_repo


@pytest.mark.parametrize(
    ("platform", "no_window", "expected_options"),
    [
        ("nt", 0x08000000, {"creationflags": 0x08000000}),
        ("nt", None, {"creationflags": 0}),
        ("posix", None, {}),
    ],
)
def test_git_uses_no_window_flag_only_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str,
    no_window: int | None, expected_options: dict[str, int],
) -> None:
    child = Mock(return_value=CompletedProcess(["git"], 0, b"ok\n", b""))
    process_api = SimpleNamespace(run=child, CompletedProcess=CompletedProcess)
    if no_window is not None:
        process_api.CREATE_NO_WINDOW = no_window
    monkeypatch.setattr(git_ops, "os", SimpleNamespace(name=platform))
    monkeypatch.setattr(git_ops, "subprocess", process_api)
    monkeypatch.setattr(git_ops, "_find_git", lambda: "git")
    env = {"GIT_INDEX_FILE": "test-index"}

    result = run_git(tmp_path, "hash-object", "--stdin", input=b"raw\0bytes", env=env)

    child.assert_called_once_with(
        ["git", "-C", str(tmp_path), "hash-object", "--stdin"],
        capture_output=True, input=b"raw\0bytes", env=env, **expected_options,
    )
    assert result.stdout == "ok\n"


@pytest.mark.slow
def test_repeated_reads_keep_git_and_frontmatter_clean(memory_cfg: AppConfig) -> None:
    """真实 Git 工作树连续读十次，只有 SQLite 访问统计发生变化。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    repo = cfg.memory_repo
    path = repo / "core" / "preferences.md"
    original = path.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()
    original_frontmatter = original.split(b"\n---\n", 1)[0]

    # 用底层命令在隔离测试仓建立 HEAD 基线，避免调用 git commit 或用户钩子。
    run_git(repo, "init", "-b", "main")
    run_git(repo, "add", "--all")
    tree = run_git(repo, "write-tree").stdout.strip()
    baseline = run_git(
        repo, "-c", "user.name=Memory Test", "-c", "user.email=memory-test@example.invalid",
        "commit-tree", tree, "-m", "T3 baseline",
    ).stdout.strip()
    run_git(repo, "update-ref", "HEAD", baseline)
    assert git_status_porcelain(repo) == ""

    for count in range(1, 11):
        response = memory_read(cfg, "core/preferences.md")
        assert response["hit_count"] == count
        assert not response["reactivated"]

    with open_db(cfg) as conn:
        stat = get_access_stats(conn, "core_preferences")
        assert stat["hit_count"] == 10
        assert stat["last_accessed"]
    result = path.read_bytes()
    assert hashlib.sha256(result).hexdigest() == original_hash
    assert result.split(b"\n---\n", 1)[0] == original_frontmatter
    assert git_status_porcelain(repo) == ""


@pytest.mark.slow
def test_cold_read_keeps_markdown_and_head_untouched_until_restore(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=True)
    note = memory_write(cfg, "episodic", "归档样例", "旧版港口规划")
    archived = memory_correct(cfg, note["id"], "archive")
    git_commit_paths(repo, [archived["rel_path"]], "归档基线")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in repo.rglob("*.md")}
    head = run_git(repo, "rev-parse", "HEAD").stdout
    for key in (note["id"], archived["rel_path"]):
        assert memory_read(cfg, key)["content"] == "旧版港口规划"
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in repo.rglob("*.md")}
    assert run_git(repo, "rev-parse", "HEAD").stdout == head and not git_worktree_status(repo)
    restored = memory_read(cfg, note["id"], restore=True)
    assert restored["reactivated"] and restored["rel_path"].startswith("episodic/")
    assert not git_worktree_status(repo)


@pytest.mark.parametrize("mode", ["append", "rewrite"])
@pytest.mark.parametrize("action", ["approve", "reject"])
@pytest.mark.slow
def test_proposal_snapshots_only_written_paths_and_publishes_approval(
    memory_cfg: AppConfig, tmp_path: Path, mode: str, action: str,
) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    output = tmp_path / "client.md"
    cfg.publish = PublishConfig(True, None, output, None)
    init_memory_repo(cfg, init_git=True)
    path = append_core_proposal(repo, "测试审批", "港区采用纸质记录。", mode=mode)
    proposal, = memory_proposals(cfg, "list")["proposals"]
    (repo / "draft.md").write_bytes(b"unrelated draft\n")
    run_git(repo, "add", "--", "draft.md")
    result = memory_proposals(cfg, action, proposal["proposal_id"])
    assert result["git_commit_sha"] == run_git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
    paths = set(run_git(repo, "diff", "--name-only", "HEAD^", "HEAD").stdout.splitlines())
    assert paths == {path.relative_to(repo).as_posix()} | ({"core/preferences.md"} if action == "approve" else set())
    assert git_worktree_status(repo) == {"draft.md": "A "}
    assert not result["publish_errors"]
    if action == "approve":
        assert result["publish_status"] == "published" and "纸质记录" in output.read_text(encoding="utf-8")
    else:
        assert result["publish_status"] == "skipped" and not output.exists()


@pytest.mark.slow
def test_approval_reports_snapshot_conflict_and_publish_error(memory_cfg: AppConfig, tmp_path: Path, monkeypatch) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    cfg.publish = PublishConfig(True, None, tmp_path, None)
    init_memory_repo(cfg, init_git=True)
    memory_write(cfg, "core", "追加偏好", "保留样本。")
    proposal, = memory_proposals(cfg, "list")["proposals"]
    head = run_git(repo, "rev-parse", "HEAD").stdout

    def concurrent_edit(*args, **kwargs):
        with (repo / "core/preferences.md").open("ab") as stream:
            stream.write(b"draft\n")
        return git_commit_paths(*args, **kwargs)

    monkeypatch.setattr(git_ops, "git_commit_paths", concurrent_edit)
    result = memory_proposals(cfg, "approve", proposal["proposal_id"])
    assert result["status"] == "approved" and not result["git_commit_sha"] and result["git_status"] == "failed"
    assert result["publish_status"] == "failed" and result["publish_errors"]
    assert run_git(repo, "rev-parse", "HEAD").stdout == head
    body = (repo / "core/preferences.md").read_text(encoding="utf-8")
    assert "保留样本" in body and "draft" in body and not memory_proposals(cfg, "list")["proposals"]


@pytest.fixture
def snapshot_repo(tmp_path: Path) -> Path:
    ensure_git_repo(tmp_path)
    (tmp_path / ".gitattributes").write_bytes(b"*.md text eol=lf\n")
    for path in ("a.md", "b.md"):
        (tmp_path / path).write_bytes(b"baseline\n")
    run_git(tmp_path, "add", "--", ".gitattributes", "a.md", "b.md")
    run_git(tmp_path, "commit", "-m", "Baseline")
    return tmp_path


@pytest.mark.slow
def test_batch_snapshot_rejects_file_changed_since_write(snapshot_repo: Path) -> None:
    before = run_git(snapshot_repo, "rev-parse", "HEAD").stdout
    frozen = {"a.md": b"first edit\n", "b.md": b"second edit\n"}
    (snapshot_repo / "a.md").write_bytes(frozen["a.md"])
    (snapshot_repo / "b.md").write_bytes(b"external overwrite\n")

    with pytest.raises(GitSnapshotConflictError) as exc:
        git_commit_paths(snapshot_repo, frozen, "Frozen batch", expected_blobs=frozen)

    assert exc.value.paths == ("b.md",)
    assert run_git(snapshot_repo, "rev-parse", "HEAD").stdout == before
    assert git_worktree_status(snapshot_repo) == {"a.md": " M", "b.md": " M"}
    assert (snapshot_repo / "b.md").read_bytes() == b"external overwrite\n"


@pytest.mark.slow
def test_batch_snapshot_uses_frozen_bytes_even_if_a_file_changes_after_validation(
    snapshot_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = {"a.md": b"frozen CRLF\r\n", "b.md": b"another frozen edit\n"}
    for path, content in frozen.items():
        (snapshot_repo / path).write_bytes(content)

    def edit_during_hash(repo: Path, *args: str, **kwargs):
        if args[0] == "hash-object":
            (repo / "a.md").write_bytes(b"external overwrite\n")
        return run_git(repo, *args, **kwargs)

    monkeypatch.setattr(git_ops, "run_git", edit_during_hash)
    assert git_commit_paths(snapshot_repo, frozen, "Frozen batch", expected_blobs=frozen)

    for path, content in frozen.items():
        assert run_git(snapshot_repo, "show", f"HEAD:{path}").stdout.encode() == content
    assert (snapshot_repo / "a.md").read_bytes() == b"external overwrite\n"
    assert git_worktree_status(snapshot_repo) == {"a.md": " M"}


@pytest.mark.slow
def test_batch_snapshot_preserves_manual_staging_on_both_index_reads(
    snapshot_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (snapshot_repo / "a.md").write_bytes(b"manually staged before snapshot\n")
    run_git(snapshot_repo, "add", "--", "a.md")
    frozen = {"a.md": b"snapshot for a\n", "b.md": b"snapshot for b\n"}
    for path, content in frozen.items():
        (snapshot_repo / path).write_bytes(content)
    late_blob = run_git(snapshot_repo, "hash-object", "-w", "--stdin", input=b"staged during snapshot\n").stdout.strip()

    def stage_after_commit(repo: Path, *args: str, **kwargs):
        result = run_git(repo, *args, **kwargs)
        if args[0] == "commit":
            run_git(repo, "update-index", "--cacheinfo", f"100644,{late_blob},b.md")
        return result

    monkeypatch.setattr(git_ops, "run_git", stage_after_commit)
    assert git_commit_paths(snapshot_repo, frozen, "Frozen batch", expected_blobs=frozen)

    for path, content in frozen.items():
        assert run_git(snapshot_repo, "show", f"HEAD:{path}").stdout.encode() == content
    assert run_git(snapshot_repo, "show", ":a.md").stdout == "manually staged before snapshot\n"
    assert run_git(snapshot_repo, "show", ":b.md").stdout == "staged during snapshot\n"
    assert git_worktree_status(snapshot_repo) == {"a.md": "MM", "b.md": "MM"}


@pytest.mark.slow
def test_batch_snapshot_creates_first_commit_preserving_unrelated_staging(tmp_path: Path) -> None:
    ensure_git_repo(tmp_path)
    assert run_git(tmp_path, "rev-parse", "--verify", "HEAD", check=False).returncode != 0
    (tmp_path / "manual.md").write_bytes(b"already staged\n")
    run_git(tmp_path, "add", "--", "manual.md")
    frozen = {"a.md": b"first file\n", "第二份.md": b"second file\n"}
    for path, content in frozen.items():
        (tmp_path / path).write_bytes(content)

    assert git_commit_paths(tmp_path, frozen, "First snapshot", expected_blobs=frozen)

    tree_paths = run_git(tmp_path, "ls-tree", "--name-only", "-z", "HEAD").stdout.rstrip("\0").split("\0")
    assert set(tree_paths) == set(frozen)
    assert git_worktree_status(tmp_path) == {"manual.md": "A "}


@pytest.mark.slow
def test_batch_snapshot_supports_pure_deletions(snapshot_repo: Path) -> None:
    removed = {"a.md": None, "b.md": None}
    for path in removed:
        (snapshot_repo / path).unlink()

    assert git_commit_paths(snapshot_repo, removed, "Deletion snapshot", expected_blobs=removed)

    assert run_git(snapshot_repo, "diff-tree", "--no-commit-id", "--name-status", "-r", "HEAD").stdout.splitlines() == [
        "D\ta.md", "D\tb.md",
    ]
    assert git_worktree_status(snapshot_repo) == {}
