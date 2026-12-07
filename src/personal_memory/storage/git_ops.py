"""记忆数据仓库的 Git 轻量封装。"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory


class GitSnapshotConflictError(RuntimeError):
    """工作树内容与做梦结束时冻结的版本有冲突。"""

    def __init__(self, paths: Iterable[str]) -> None:
        self.paths = tuple(sorted(paths))
        super().__init__(f"Git 快照内容冲突：{', '.join(self.paths)}")


def _find_git() -> str:
    git_exe = shutil.which("git")
    if git_exe:
        return git_exe
    if os.name == "nt":
        program_dirs = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
        )
        local = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        winget = local / "Microsoft" / "WinGet"
        candidates = (
            *(directory / "Git" / "cmd" / "git.exe" for directory in program_dirs),
            local / "Programs" / "Git" / "cmd" / "git.exe",
            winget / "Links" / "git.exe",
            *sorted((winget / "Packages").glob("Git.MinGit*/cmd/git.exe")),
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    raise RuntimeError("未找到 git 可执行文件，请确保 git 在 PATH 中。")


def run_git(
    repo_dir: Path, *args: str, check: bool = True, input: str | bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """在指定仓库执行 Git，按需原样传递二进制标准输入。"""
    cmd = [_find_git(), "-C", str(repo_dir), *args]
    raw_input = input.encode("utf-8") if isinstance(input, str) else input
    # 常驻控制台由 pythonw 启动，Git 子进程无需创建控制台窗口。
    launch_options = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
    result = subprocess.run(cmd, capture_output=True, input=raw_input, env=env, **launch_options)
    decoded = subprocess.CompletedProcess(
        result.args, result.returncode, result.stdout.decode("utf-8", errors="replace"),
        result.stderr.decode("utf-8", errors="replace"),
    )
    if check:
        decoded.check_returncode()
    return decoded


def ensure_git_repo(repo_dir: Path) -> bool:
    """若目录尚未初始化 Git 仓库则初始化，返回是否新建。"""
    if (repo_dir / ".git").exists():
        return False
    run_git(repo_dir, "init", "-b", "main")
    # 确保局部提交身份存在，避免夜间自动提交失败
    name_res = run_git(repo_dir, "config", "user.name", check=False)
    if not name_res.stdout.strip():
        run_git(repo_dir, "config", "user.name", "Personal Memory Bot")
    email_res = run_git(repo_dir, "config", "user.email", "personal-memory@localhost")
    return True


def git_status_porcelain(repo_dir: Path) -> str:
    """返回 git status --porcelain 输出。"""
    res = run_git(repo_dir, "status", "--porcelain")
    return res.stdout.strip()


def git_worktree_status(repo_dir: Path) -> dict[str, str]:
    """读取精确相对路径及其两列 porcelain 状态。"""
    status = run_git(repo_dir, "--no-optional-locks", "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all")
    return {entry[3:]: entry[:2] for entry in status.stdout.split("\0") if entry}


def _worktree_blob(root: Path, rel_path: str) -> bytes | None:
    """读取仓内普通文件，区分缺失与链接、目录或不可读文件。"""
    path = root / rel_path
    if path.resolve() != path:
        raise OSError("Git 快照路径指向链接。")
    try:
        return path.read_bytes()
    except FileNotFoundError:
        if path.is_symlink():
            raise
        return None


def _blob_matches(root: Path, rel_path: str, expected: bytes | None) -> bool:
    try:
        return _worktree_blob(root, rel_path) == expected
    except (OSError, RuntimeError):
        return False


def _index_entries(repo: Path, env: Mapping[str, str]) -> dict[str, list[tuple[str, str, str]]]:
    """读取索引中的对象、文件模式和暂存阶段，以保留人工暂存。"""
    result = run_git(repo, "ls-files", "--stage", "-z", env=env)
    entries: dict[str, list[tuple[str, str, str]]] = {}
    for entry in filter(None, result.stdout.split("\0")):
        metadata, path = entry.split("\t", 1)
        mode, object_id, stage = metadata.split()
        entries.setdefault(path, []).append((mode, object_id, stage))
    return entries


def _put_index_entries(
    repo: Path, env: Mapping[str, str], entries: Mapping[str, tuple[str, str] | None], object_id_size: int,
) -> None:
    """用 NUL 分隔批量更新，保留中文、制表符等合法路径。"""
    removed = ("0", "0" * object_id_size)
    data = bytearray()
    for path, entry in entries.items():
        mode, object_id = entry or removed
        data.extend(f"{mode} {object_id}\t{path}\0".encode("utf-8"))
    run_git(repo, "update-index", "-z", "--index-info", input=bytes(data), env=env)


def _hash_blobs(repo: Path, scratch: Path, env: Mapping[str, str], blobs: Mapping[str, bytes | None]) -> dict[str, str]:
    """从临时文件批量读入冻结字节，关闭文件名对应的 Git 转换滤镜。"""
    paths = [path for path, blob in blobs.items() if blob is not None]
    inputs = []
    for number, path in enumerate(paths):
        target = scratch / f"blob-{number}"
        target.write_bytes(blobs[path])
        name = target.as_posix().replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r')
        inputs.append(f'"{name}"\n')
    if not inputs:
        return {}
    result = run_git(repo, "hash-object", "-w", "--no-filters", "--stdin-paths", input="".join(inputs), env=env)
    return dict(zip(paths, result.stdout.splitlines(), strict=True))


def _refresh_real_index(
    repo: Path, index: Path, scratch: Path, env: dict[str, str],
    baseline: dict[str, list[tuple[str, str, str]]], entries: dict[str, tuple[str, str] | None], object_id_size: int,
) -> None:
    """持有 Git 索引写锁，推进未被人工暂存的条目，保留工作树。"""
    if not entries:
        return
    lock = index.with_name(index.name + ".lock")
    try:
        handle = lock.open("xb")
    except FileExistsError:
        return
    installed = False
    try:
        with handle:
            refresh_env = {**env, "GIT_INDEX_FILE": str(scratch)}
            if index.exists():
                shutil.copyfile(index, scratch)
            else:
                run_git(repo, "read-tree", "--empty", env=refresh_env)
            staged = _index_entries(repo, refresh_env)
            refresh = {path: entry for path, entry in entries.items() if staged.get(path) == baseline.get(path)}
            if not refresh:
                return
            _put_index_entries(repo, refresh_env, refresh, object_id_size)
            with scratch.open("rb") as patched:
                shutil.copyfileobj(patched, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(lock, index)
        installed = True
    finally:
        if not installed:
            lock.unlink(missing_ok=True)


def git_commit_paths(
    repo_dir: Path, rel_paths: Iterable[str], message: str,
    expected_blobs: Mapping[str, bytes | None] | None = None,
) -> str | None:
    """从独立索引提交指定的字节版本，保留人工工作树与暂存内容。"""
    paths = set(rel_paths)
    for path in paths:
        relative = PurePosixPath(path)
        if (not relative.parts or relative.as_posix() != path or relative.is_absolute()
                or PureWindowsPath(path).drive or ".." in relative.parts or "\\" in path or "\0" in path
                or any(part.lower() == ".git" for part in relative.parts)):
            raise ValueError("Git 快照仅接受数据仓内的规范相对文件路径。")
    if not paths:
        return None
    repo = repo_dir.resolve()
    env = dict(os.environ)
    env.pop("GIT_INDEX_FILE", None)
    probe = run_git(repo, "rev-parse", "--path-format=absolute", "--show-toplevel", "--git-path", "index",
                    "--verify", "--quiet", "HEAD", env=env, check=False)
    info = probe.stdout.splitlines()
    if len(info) not in (2, 3) or probe.returncode not in (0, 1):
        probe.check_returncode()
        raise ValueError("无法识别数据仓的 Git 索引。")
    root, index_path, *heads = info
    if Path(root).resolve() != repo:
        raise ValueError("Git 工作树根目录与数据仓不一致。")

    if expected_blobs is None:
        selected = paths & git_worktree_status(repo).keys()
        blobs = {path: _worktree_blob(repo, path) for path in selected}
    else:
        if paths != set(expected_blobs):
            raise ValueError("快照路径必须与冻结内容逐项对应。")
        blobs = dict(expected_blobs)
    conflicts = [path for path, blob in blobs.items() if not _blob_matches(repo, path, blob)]
    if conflicts:
        raise GitSnapshotConflictError(conflicts)
    if not blobs:
        return None

    index = Path(index_path)
    with TemporaryDirectory(prefix="dream-index-", dir=index.parent) as directory:
        temp = Path(directory)
        frozen_env = {**env, "GIT_INDEX_FILE": str(temp / "frozen")}
        run_git(repo, "read-tree", heads[0] if heads else "--empty", env=frozen_env)
        baseline = _index_entries(repo, frozen_env)
        object_ids = _hash_blobs(repo, temp, frozen_env, blobs)
        entries: dict[str, tuple[str, str] | None] = {}
        for path, blob in sorted(blobs.items()):
            previous = baseline.get(path)
            if blob is None:
                if previous is None:
                    continue
                entry = None
            else:
                object_id = object_ids[path]
                mode = previous[0][0] if previous and previous[0][0] in ("100644", "100755") else "100644"
                if previous == [(mode, object_id, "0")]:
                    continue
                entry = (mode, object_id)
            entries[path] = entry
        if not entries:
            return None
        sample_oid = next(iter(object_ids.values()), "")
        if not sample_oid:
            # 纯删除批次从已有基线获取对象哈希长度，兼容 SHA-256 数据仓。
            sample_oid = baseline[next(iter(entries))][0][1]
        object_id_size = len(sample_oid)
        _put_index_entries(repo, frozen_env, entries, object_id_size)
        staged_before = _index_entries(repo, env)
        refreshable = {path: entry for path, entry in entries.items() if staged_before.get(path) == baseline.get(path)}
        # 真实提交读取独立索引，真实索引随后沿用同一批提交条目。
        run_git(repo, "commit", "-m", message, env=frozen_env)
        sha = run_git(repo, "rev-parse", "--short", "HEAD", env=env).stdout.strip()
        _refresh_real_index(repo, index, temp / "refresh", env, baseline, refreshable, object_id_size)
        return sha


def git_commit_all(repo_dir: Path, message: str) -> str | None:
    """暂存全部已跟踪/未忽略改动并提交；无改动返回 None，有改动返回短 SHA。"""
    if not git_status_porcelain(repo_dir):
        return None
    run_git(repo_dir, "add", "-A")
    run_git(repo_dir, "commit", "-m", message)
    sha = run_git(repo_dir, "rev-parse", "--short", "HEAD").stdout.strip()
    return sha
