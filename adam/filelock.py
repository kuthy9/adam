"""跨进程的文件锁：正在运行的生命和 Kris 的命令行会同时读写同一个文件（钱包、账号申请）。"""

from __future__ import annotations

import fcntl
import threading
from contextlib import contextmanager
from pathlib import Path

_local = threading.local()


class Busy(Exception):
    """别的进程正拿着这把锁（只在 wait=False 时抛）。"""


@contextmanager
def locked(path: str | Path, wait: bool = True):
    """对 path 加排他锁。同一线程里可以重入（嵌套调用不会自己锁死自己）。
    wait=False：别人拿着就不等，抛 Busy。拿着锁的进程没了，锁自己就放开。"""
    key = str(Path(path).resolve())
    held = getattr(_local, "held", None)
    if held is None:
        held = _local.held = {}
    if held.get(key):
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise Busy(str(path)) from None
        held[key] = 1
        try:
            yield
        finally:
            held[key] = 0
            fcntl.flock(f, fcntl.LOCK_UN)
