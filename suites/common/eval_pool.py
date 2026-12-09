#!/usr/bin/env python3
"""Cross-process and thread-safe slot pool for shared patch evaluation."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows local fallback
    fcntl = None  # type: ignore[assignment]
    import msvcrt
else:
    msvcrt = None  # type: ignore[assignment]

_SLOT_LOCK_RE = re.compile(r"^slot-(\d+)\.lock$")


def _try_lock_fd(fd: int) -> bool:
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        except OSError:
            return False
    assert msvcrt is not None
    if os.fstat(fd).st_size == 0:
        os.write(fd, b"\0")
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


def _unlock_fd(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    assert msvcrt is not None
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class EvalSlotLease:
    """Exclusive lease for one evaluation slot across threads and processes."""

    def __init__(
        self,
        pool: SharedEvalSlotPool,
        slot: int,
        pool_size: int,
        fd: int,
        lock_path: Path,
        meta_path: Path,
    ) -> None:
        self._pool = pool
        self.slot = slot
        self.pool_size = pool_size
        self._fd = fd
        self.lock_path = lock_path
        self.meta_path = meta_path
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            try:
                self.meta_path.unlink()
            except OSError:
                pass
            try:
                _unlock_fd(self._fd)
            finally:
                os.close(self._fd)
        finally:
            self._pool._release_local(self.slot)

    def __enter__(self) -> EvalSlotLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class SharedEvalSlotPool:
    """File-lock backed slot pool shared across all concurrent suite processes."""

    def __init__(self, pool_dir: Path | str, max_workers: int = 5, poll_interval: float = 0.2) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self.pool_dir = Path(pool_dir)
        self.max_workers = max_workers
        self.poll_interval = poll_interval
        self._acquire_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._local_claimed: set[int] = set()

    def _release_local(self, slot: int) -> None:
        with self._state_lock:
            self._local_claimed.discard(slot)

    def acquire(self, metadata: dict[str, Any] | None = None) -> EvalSlotLease:
        """Block until one of slots 0..max_workers-1 is acquired, returning its lease."""
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        with self._acquire_lock:
            while True:
                for idx in range(self.max_workers):
                    with self._state_lock:
                        if idx in self._local_claimed:
                            continue
                    lock_path = self.pool_dir / f"slot-{idx}.lock"
                    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
                    if not _try_lock_fd(fd):
                        os.close(fd)
                        continue
                    with self._state_lock:
                        self._local_claimed.add(idx)
                    meta_path = self.pool_dir / f"slot-{idx}.meta.json"
                    payload: dict[str, Any] = {
                        "slot": idx,
                        "pool_size": self.max_workers,
                        "pid": os.getpid(),
                        "acquired_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    }
                    if metadata:
                        payload.update(metadata)
                    try:
                        _atomic_write_json(meta_path, payload)
                    except Exception:
                        try:
                            _unlock_fd(fd)
                        finally:
                            os.close(fd)
                            self._release_local(idx)
                        raise
                    return EvalSlotLease(self, idx, self.max_workers, fd, lock_path, meta_path)
                time.sleep(self.poll_interval)


def inspect_active_slots(pool_dir: Path | str) -> list[dict[str, Any]]:
    """Return metadata for slots currently locked by live evaluation processes."""
    directory = Path(pool_dir)
    if not directory.is_dir():
        return []
    candidates: list[tuple[int, Path]] = []
    for entry in directory.iterdir():
        match = _SLOT_LOCK_RE.match(entry.name)
        if match and entry.is_file():
            candidates.append((int(match.group(1)), entry))
    candidates.sort(key=lambda item: item[0])

    active: list[dict[str, Any]] = []
    for idx, lock_path in candidates:
        try:
            fd = os.open(lock_path, os.O_RDWR)
        except OSError:
            continue
        locked_by_other = False
        try:
            if _try_lock_fd(fd):
                _unlock_fd(fd)
            else:
                locked_by_other = True
        finally:
            os.close(fd)
        if not locked_by_other:
            continue

        info: dict[str, Any] = {"slot": idx, "lock_file": str(lock_path)}
        meta_path = directory / f"slot-{idx}.meta.json"
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    info.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass
        active.append(info)
    return active


def _default_pool_dir() -> Path:
    env_dir = os.environ.get("RUSTBENCH_EVAL_POOL_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    host_root = Path(os.environ.get("RUSTBENCH_HOST_ROOT") or (Path.home() / "xpc"))
    return host_root / "eval-pool"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Show active evaluation pool slots")
    parser.add_argument("--pool-dir", help="Shared evaluation pool directory")
    parser.add_argument("--json", action="store_true", help="Print status as JSON")
    args = parser.parse_args(argv)

    pool_dir = Path(args.pool_dir) if args.pool_dir else _default_pool_dir()
    active = inspect_active_slots(pool_dir)
    if args.json:
        print(json.dumps({"pool_dir": str(pool_dir), "active_count": len(active), "slots": active}, indent=2, ensure_ascii=False))
        return 0
    if not active:
        print(f"Eval pool ({pool_dir}): idle (0 active slots)")
        return 0
    print(f"Eval pool ({pool_dir}): {len(active)} active slot(s)")
    for item in active:
        slot = item.get("slot", "?")
        pool_size = item.get("pool_size", "?")
        agent = item.get("agent", "?")
        iid = item.get("instance_id", "?")
        pid = item.get("pid", "?")
        eval_id = item.get("eval_id", "?")
        acquired = item.get("acquired_at", "?")
        print(f"  slot {slot}/{pool_size}: {agent}/{iid} pid={pid} eval_id={eval_id} since={acquired}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
