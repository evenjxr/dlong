"""SQLite 可恢复快照与追加记录；文件锁随进程退出自动释放。"""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any


class SessionStore:
    """事务保存检查点和原始记录，以 OS 文件锁和版本防止重复恢复。"""
    _owners: dict[tuple[str, str], Any] = {}
    _guard = threading.RLock()

    def __init__(self, path: str | Path):
        """创建数据库父目录与表结构；不持久保留进程占有标记。"""
        self.path = str(Path(path).expanduser().resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    run_id TEXT PRIMARY KEY, snapshot TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_records (
                    run_id TEXT NOT NULL, record_id INTEGER NOT NULL,
                    record_json TEXT NOT NULL, PRIMARY KEY(run_id,record_id)
                );
            """)

    @contextmanager
    def _connect(self):
        """建立连接并在事务完成或失败后显式关闭。"""
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, run_id: str, snapshot: dict, records: list[dict] | None = None, *, expected_version: int | None = None) -> int:
        """同一事务写入快照和全量去重原始记录，返回新版本号。"""
        encoded = json.dumps(snapshot, ensure_ascii=False)
        if records is None:
            records = snapshot.get("context", {}).get("records", []) if isinstance(snapshot.get("context"), dict) else []
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version FROM sessions WHERE run_id=?", (run_id,)).fetchone()
            current = int(row["version"]) if row else -1
            if expected_version is not None and current != expected_version:
                raise ValueError("stale session version")
            version = current + 1
            db.execute("INSERT INTO sessions(run_id,snapshot,version,updated_at) VALUES(?,?,?,?) ON CONFLICT(run_id) DO UPDATE SET snapshot=excluded.snapshot,version=excluded.version,updated_at=excluded.updated_at", (run_id, encoded, version, time.time()))
            for record in records:
                record_id = record.get("record_id", record.get("id", record.get("sequence")))
                if not isinstance(record_id, int):
                    raise ValueError("record requires an integer record_id")
                saved = deepcopy(record)
                saved.setdefault("run_id", run_id)
                db.execute("INSERT OR IGNORE INTO session_records(run_id,record_id,record_json) VALUES(?,?,?)", (saved.get("run_id") or run_id, record_id, json.dumps(saved, ensure_ascii=False)))
        return version

    def load(self, run_id: str) -> dict | None:
        """读取快照并返回 _store_version；客户端与凭据由调用方重新注入。"""
        with self._connect() as db:
            row = db.execute("SELECT snapshot,version FROM sessions WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        snapshot = json.loads(row["snapshot"])
        snapshot["_store_version"] = int(row["version"])
        return snapshot

    def records(self, run_id: str, after_id: int | None = None) -> list[dict]:
        """读取保持 scope、时间与原始 payload 的只追加记录。"""
        with self._connect() as db:
            rows = db.execute("SELECT record_json FROM session_records WHERE run_id=? AND record_id>? ORDER BY record_id", (run_id, after_id or 0)).fetchall()
        return [json.loads(row["record_json"]) for row in rows]

    def claim(self, run_id: str, expected_version: int | None = None) -> bool:
        """占有本地运行；进程退出 OS 自动释放，不会永久卡死。"""
        key = (self.path, run_id)
        with self._guard:
            if key in self._owners:
                return False
            lock_dir = Path(self.path + ".locks")
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock_path = lock_dir / hashlib.sha256(run_id.encode()).hexdigest()
            stream = lock_path.open("a+b")
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                return False
            snapshot = self.load(run_id)
            if snapshot is None or (expected_version is not None and snapshot["_store_version"] != expected_version):
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                stream.close()
                return False
            self._owners[key] = stream
            return True

    def release(self, run_id: str) -> None:
        """释放当前进程持有的运行锁。"""
        with self._guard:
            stream = self._owners.pop((self.path, run_id), None)
            if stream is not None:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                stream.close()
