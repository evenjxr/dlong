"""用户持久化数据：SQLite 会话快照与 append-only 记录日志。"""
from __future__ import annotations

from ..utils.logging import get_logger

logger = get_logger("store")

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterator


class SessionStore:
    """按 session_id 保存会话快照和完整历史记录。

    快照只包含配置与运行状态；上下文不持久化，恢复时由记录日志投影重建。
    新记录与快照在同一事务中落盘，避免崩溃产生不一致。
    """

    _owners: dict[tuple[str, str], Any] = {}
    _guard = threading.RLock()

    def __init__(self, path: str | Path):
        self.path = str(Path(path).expanduser().resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        logger.debug("session store opened: %s", self.path)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    snapshot TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_records (
                    session_id TEXT NOT NULL,
                    record_id INTEGER NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY(session_id, record_id)
                );
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(
        self,
        session_id: str,
        snapshot: dict[str, Any],
        *,
        records: list[dict[str, Any]] = (),
        expected_version: int | None = None,
    ) -> int:
        """在单事务内追加记录并更新快照，返回新版本号。"""
        encoded = json.dumps(snapshot, ensure_ascii=False)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT version FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            current = int(row["version"]) if row else -1
            if expected_version is not None and current != expected_version:
                raise ValueError("stale session version")
            for record in records:
                db.execute(
                    "INSERT INTO session_records(session_id,record_id,record_json) VALUES(?,?,?)",
                    (session_id, record["id"], json.dumps(record, ensure_ascii=False)),
                )
            version = current + 1
            db.execute(
                "INSERT INTO sessions(session_id,snapshot,version,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET snapshot=excluded.snapshot,"
                "version=excluded.version,updated_at=excluded.updated_at",
                (session_id, encoded, version, time.time()),
            )
        logger.debug("session saved: %s (records=%d, version=%d)", session_id, len(records), version)
        return version

    def load(self, session_id: str) -> dict[str, Any] | None:
        """读取会话快照；不存在时返回 None。"""
        with self._connect() as db:
            row = db.execute(
                "SELECT snapshot,version FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        snapshot = json.loads(row["snapshot"])
        snapshot["_version"] = int(row["version"])
        logger.debug("session loaded: %s (version=%d)", session_id, snapshot["_version"])
        return snapshot

    def records(self, session_id: str) -> list[dict[str, Any]]:
        """按记录序号返回完整会话日志。"""
        with self._connect() as db:
            rows = db.execute(
                "SELECT record_json FROM session_records WHERE session_id=? ORDER BY record_id",
                (session_id,),
            ).fetchall()
        return [json.loads(row["record_json"]) for row in rows]

    def max_record_id(self, session_id: str) -> int:
        """返回已落盘的最大记录序号，空会话为 0。"""
        with self._connect() as db:
            row = db.execute(
                "SELECT MAX(record_id) AS top FROM session_records WHERE session_id=?",
                (session_id,),
            ).fetchone()
        return int(row["top"] or 0)

    def claim(self, session_id: str, expected_version: int | None = None) -> bool:
        """跨进程互斥租约；同一会话同时只有一个执行者。"""
        key = (self.path, session_id)
        with self._guard:
            if key in self._owners:
                return False
            lock_dir = Path(self.path + ".locks")
            lock_dir.mkdir(parents=True, exist_ok=True)
            stream = (lock_dir / hashlib.sha256(session_id.encode()).hexdigest()).open("a+b")
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                return False
            try:
                snapshot = self.load(session_id)
                if snapshot is None or (
                    expected_version is not None and snapshot["_version"] != expected_version
                ):
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                    stream.close()
                    return False
            except BaseException:
                stream.close()
                raise
            self._owners[key] = stream
            return True

    def release(self, session_id: str) -> None:
        """释放会话租约。"""
        with self._guard:
            stream = self._owners.pop((self.path, session_id), None)
            if stream is not None:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                stream.close()


__all__ = ["SessionStore"]
