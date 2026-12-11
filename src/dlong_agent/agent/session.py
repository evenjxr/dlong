"""Session：会话标识、工作区、append-only 记录日志与当前运行状态。"""
from __future__ import annotations

from ..utils.logging import get_logger

logger = get_logger("session")

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Callable
import uuid

from ..utils.errors import AgentError
from ..model import ChatMessage
from ..store import SessionStore
from ..utils.workspace import validate_workspace
from .run_state import RunState


@dataclass(frozen=True)
class SessionConfig:
    """一个会话的工作区、上下文预算和持久化位置。"""

    workspace: Path = Path.cwd()
    context_window: int | None = None   # 模型输入窗口（token）；触发阈值按它的 92% 计算
    session_db: Path | None = None
    log_dir: Path | None = None
    log_content: bool = False


class Session:
    """一个用户的一条会话；记录日志 append-only，上下文从不持久化。"""

    def __init__(
        self,
        config: SessionConfig | None = None,
        *,
        session_id: str | None = None,
        output: Any = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config or SessionConfig()
        self.session_id = session_id or uuid.uuid4().hex
        self.workspace = validate_workspace(self.config.workspace)
        self.output = output
        self.cancelled = cancelled
        self.run_state: RunState | None = None
        self.lock = RLock()
        self._records: list[dict[str, Any]] = []
        self._next_id = 1
        self._synced_id = 0
        self.version = 0
        self.store = (
            SessionStore(self.config.session_db) if self.config.session_db is not None else None
        )

    # ---- 记录日志（唯一事实源） ----

    def _append_record(self, kind: str, payload: Any, run_id: str | None) -> dict[str, Any]:
        record = {
            "id": self._next_id,
            "kind": kind,
            "run_id": run_id or (self.run_state.run_id if self.run_state else None),
            "payload": deepcopy(payload),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._records.append(record)
        self._next_id += 1
        return deepcopy(record)

    def append(self, message: ChatMessage, *, kind: str = "message") -> dict[str, Any]:
        """追加一条真实对话消息；payload 含 provider_items 以便完整重建。"""
        return self._append_record(kind, asdict(message), None)

    def append_event(self, kind: str, payload: Any) -> dict[str, Any]:
        """追加生命周期事件（summary、human_request 等），不进入模型消息。"""
        return self._append_record(kind, payload, None)

    def records(self) -> list[dict[str, Any]]:
        """返回完整记录日志副本；修改返回值不影响内部状态。"""
        return deepcopy(self._records)

    # ---- 持久化：快照 + 待同步记录，单事务原子落盘 ----

    def _snapshot(self) -> dict[str, Any]:
        """快照只保存配置与运行状态；上下文由记录投影重建，不在此持久化。"""
        return {
            "version": 1,
            "session_id": self.session_id,
            "workspace": str(self.workspace),
            "run_state": self.run_state.snapshot() if self.run_state is not None else None,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }

    def save(self) -> None:
        """把待同步记录与快照在单事务中写入存储。"""
        if self.store is None:
            return
        logger.debug("session save: %s (records=%d)", self.session_id, len(self._records))
        with self.lock:
            pending = [record for record in self._records if record["id"] > self._synced_id]
            self.version = self.store.save(
                self.session_id,
                self._snapshot(),
                records=pending,
                expected_version=self.version,
            )
            self._synced_id = self._records[-1]["id"] if self._records else self._synced_id

    def claim(self) -> bool:
        """占有会话租约；同一会话同时只有一个执行者。"""
        logger.debug("session claim: %s", self.session_id)
        with self.lock:
            if self.store is None:
                return True
            if self.version == 0 and self.store.load(self.session_id) is None:
                self.version = self.store.save(
                    self.session_id, self._snapshot(), expected_version=-1
                )
            return self.store.claim(self.session_id, self.version)

    def release(self) -> None:
        """释放会话租约。"""
        with self.lock:
            if self.store is not None:
                self.store.release(self.session_id)

    @classmethod
    def load(
        cls,
        config: SessionConfig,
        session_id: str,
        *,
        output: Any = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> "Session":
        """按 session_id 恢复：记录日志完整载入，上下文留给投影重建。"""
        if config.session_db is None:
            raise AgentError("session_db is required to load a session")
        store = SessionStore(config.session_db)
        saved = store.load(session_id)
        if saved is None:
            raise AgentError("unknown session_id")
        if saved.get("version") != 1:
            raise AgentError("unsupported session snapshot version")
        session = cls(config, session_id=session_id, output=output, cancelled=cancelled)
        if saved["workspace"] != str(session.workspace):
            raise AgentError("session workspace mismatch")
        context_config = saved.get("context_config", {})
        if context_config:
            session.config = SessionConfig(
                workspace=config.workspace,
                session_db=config.session_db,
                log_dir=config.log_dir,
                log_content=config.log_content,
            )
        session._records = store.records(session_id)
        logger.info("session loaded: %s (records=%d)", session_id, len(session._records))
        session._next_id = (session._records[-1]["id"] + 1) if session._records else 1
        session._synced_id = session._records[-1]["id"] if session._records else 0
        raw_run = saved.get("run_state")
        session.run_state = RunState.restore(raw_run) if raw_run else None
        session.version = saved["_version"]
        return session


__all__ = ["Session", "SessionConfig"]
