"""把 data/ 拷成一份一致的快照，供 sync_logs.sh 推回 GitHub。

data/ 本身不进仓库（容器一直在写它），这里拷一份到 snapshots/data/：
- SQLite 数据库（*.db）用 SQLite 的备份接口只读地拷，不会拷到写了一半的文件；
- 锁文件、临时文件、SQLite 的日志文件不拷；
- 快照和 data/ 保持一致：data/ 里删掉的文件，快照里也删掉。

在 NAS 宿主机上用系统自带的 python3 跑，只用标准库。
用法：python3 scripts/snapshot_data.py data snapshots/data
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

SKIP_SUFFIXES = (".lock", ".tmp", "-journal", "-wal", "-shm")
# GitHub 拒收 100MB 以上的文件，而且一旦提交过，之后每次推送都会失败；超过的文件保留上一次的快照
MAX_FILE_BYTES = 90 * 1024 * 1024


def _wanted(path: Path) -> bool:
    return path.is_file() and not path.name.endswith(SKIP_SUFFIXES)


def _copy_sqlite(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".part")
    tmp.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
    target = sqlite3.connect(tmp)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    tmp.replace(dst)


def snapshot(src: Path, dst: Path) -> list[str]:
    """把 src 拷成 dst 的快照，返回警告（拷不了的文件会保留上一次的快照）。"""
    src, dst = Path(src), Path(dst)
    warnings: list[str] = []
    keep: set[Path] = set()
    for f in sorted(p for p in src.rglob("*") if _wanted(p)):
        rel = f.relative_to(src)
        out = dst / rel
        keep.add(rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            size = f.stat().st_size
            if size > MAX_FILE_BYTES:
                warnings.append(f"{rel}: {size / 1024 / 1024:.0f}MB 太大，GitHub 收不下，保留上一次的快照")
                continue
            if f.suffix == ".db":
                _copy_sqlite(f, out)
            else:
                shutil.copyfile(f, out)
        except (OSError, sqlite3.Error) as exc:
            warnings.append(f"{rel}: {type(exc).__name__}: {exc}")
    if dst.exists():
        for f in sorted(dst.rglob("*"), reverse=True):
            rel = f.relative_to(dst)
            if f.is_file() and rel not in keep:
                f.unlink()
            elif f.is_dir() and not any(f.iterdir()):
                f.rmdir()
    return warnings


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("用法：python3 scripts/snapshot_data.py <data 目录> <快照目录>", file=sys.stderr)
        return 2
    for w in snapshot(Path(args[0]), Path(args[1])):
        print(f"警告：{w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
