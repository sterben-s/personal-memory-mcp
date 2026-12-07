"""收割与做梦共用的跨进程单实例锁。"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from personal_memory.models import now_iso

__all__ = ["DreamLock", "DreamLockError"]

_HELD_DREAM: ContextVar[tuple[int, Path] | None] = ContextVar("held_dream_lock", default=None)


class DreamLockError(RuntimeError):
    """已有收割或做梦进程持锁，或当前无法安全取得锁。"""


def _pid_alive(pid: int) -> bool:
    """只探测进程存活，Windows 上避免使用有终止语义的 os.kill。"""
    if not 0 < pid <= 2**31 - 1:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87  # 无效 PID 代表进程已退出。
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class DreamLock:
    """原子独占 dream.lock，超过时限且持有进程已退出时回收。"""

    def __init__(self, memory_repo: Path, *, purpose: str = "dream", stale_seconds: float = 7200) -> None:
        self.path = Path(memory_repo).resolve() / ".index" / "dream.lock"
        self._purpose = purpose
        self._stale_seconds = stale_seconds
        self._token: str | None = None
        self._context_token = None
        self._borrowed = False

    @contextmanager
    def _guard(self) -> Iterator[None]:
        """串行化锁文件交接，防止检查陈旧后误删另一进程刚建的锁。"""
        # 保留协调文件的 inode，系统会在进程退出时释放其字节锁。
        with self.path.with_suffix(".guard").open("a+b") as file:
            if os.name == "nt":
                import msvcrt

                try:
                    msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
                except OSError:
                    raise DreamLockError("无法安全取得做梦锁。") from None
                try:
                    yield
                finally:
                    file.seek(0)
                    msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(file.fileno(), fcntl.LOCK_EX)
                yield

    def _read_metadata(self) -> dict:
        """容忍进程崩溃留下的空文件或不完整锁记录。"""
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def is_locked(self) -> bool:
        """只读检查当前锁，供无写入的预览使用。"""
        try:
            stat = self.path.stat()
            payload = self._read_metadata()
        except FileNotFoundError:
            return False
        started_at = stat.st_mtime
        try:
            started_at = datetime.fromisoformat(payload.get("started_at", "")).timestamp()
        except (TypeError, ValueError, OverflowError, OSError):
            pass
        pid = payload.get("pid")
        return time.time() - started_at <= self._stale_seconds or (type(pid) is int and _pid_alive(pid))

    def __enter__(self) -> DreamLock:
        """尝试取得锁，同一调用上下文中的内嵌收割可沿用做梦锁。"""
        if self._token is not None or self._borrowed:
            raise DreamLockError("此锁实例已进入上下文。")
        if self._purpose == "harvest" and _HELD_DREAM.get() == (os.getpid(), self.path):
            self._borrowed = True
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._guard():
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
            try:
                fd = os.open(self.path, flags, 0o600)
            except FileExistsError:
                if self.is_locked():
                    raise DreamLockError("已有收割或做梦进程持锁。") from None
                self.path.unlink(missing_ok=True)
                fd = os.open(self.path, flags, 0o600)
            token = uuid4().hex
            try:
                with os.fdopen(fd, "wb") as file:
                    data = {"pid": os.getpid(), "started_at": now_iso(), "purpose": self._purpose, "token": token}
                    file.write((json.dumps(data) + "\n").encode("utf-8"))
                    file.flush()
                    os.fsync(file.fileno())
            except BaseException:
                self.path.unlink(missing_ok=True)
                raise
            self._token = token
        if self._purpose == "dream":
            self._context_token = _HELD_DREAM.set((os.getpid(), self.path))
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """离开上下文时仅释放当前实例拥有的锁。"""
        if self._borrowed:
            self._borrowed = False
            return
        try:
            with self._guard():
                try:
                    payload = self._read_metadata()
                except FileNotFoundError:
                    return
                if self._token is not None and payload.get("token") == self._token:
                    self.path.unlink(missing_ok=True)
        finally:
            self._token = None
            if self._context_token is not None:
                _HELD_DREAM.reset(self._context_token)
                self._context_token = None
