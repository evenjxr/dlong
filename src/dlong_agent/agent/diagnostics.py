"""尽力记录有界的任务诊断信息，不影响智能体的控制流程。"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import traceback

_LOG = logging.getLogger(__name__)
_SECRET_KEY = re.compile(r"api.?key|authorization|password|secret|token|credential", re.I)


class RunJournal:
    """记录脱敏且限制大小的任务日志，仅显式开启时保存内容载荷。"""
    def __init__(self, directory: Path, task_id: str, *, content=False, providers=()):
        """收集已知凭据用于脱敏并以受限权限独占创建日志文件，不遍历环境或序列化提供方对象。"""
        self.path = Path(directory) / f"{task_id}.jsonl"
        self.task_id, self.content = task_id, content
        self.started = time.monotonic()
        self.seq = 0
        self._lock = threading.RLock()
        self._stream = None
        self._warned = False
        # Only known credential variables and configured provider credentials; never
        # enumerate the environment or serialize provider/client objects.
        self._secrets = [os.getenv(key) for key in (
            "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DLONG_API_KEY",
        )]
        for provider in providers:
            self._secrets.extend([getattr(provider, "_api_key", None),
                                  getattr(getattr(provider, "client", None), "api_key", None)])
        self._secrets = sorted({v for v in self._secrets if isinstance(v, str) and v}, key=len, reverse=True)
        try:
            # Reject the selected directory (and its immediate container) if linked.
            # Do not reject platform aliases higher up, such as macOS /var.
            if self.path.parent.is_symlink() or self.path.parent.parent.is_symlink():
                raise OSError("log directory must not be a symlink")
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow, 0o600)
            except FileExistsError:
                # 同一运行恢复（resume/崩溃续跑）：定位到末尾追加续写，不重建。
                fd = os.open(self.path, os.O_WRONLY | nofollow, 0o600)
                os.lseek(fd, 0, os.SEEK_END)
            self._stream = os.fdopen(fd, "w", encoding="utf-8")
        except OSError:
            self._warn()

    def _warn(self):
        """最多报告一次文件日志不可用，忽略日志系统自身异常。"""
        if not self._warned:
            self._warned = True
            try:
                _LOG.warning("File diagnostics unavailable; continuing without file logging")
            except Exception:
                pass

    def scrub(self, value):
        """递归遮盖敏感字段、已知凭据与常见令牌格式，包括字符串内嵌的 JSON。"""
        if isinstance(value, dict):
            return {str(k): "[REDACTED]" if _SECRET_KEY.search(str(k)) else self.scrub(v)
                    for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.scrub(v) for v in value]
        if not isinstance(value, str):
            return value
        for secret in self._secrets:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)\bBearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", value)
        value = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", value)
        # JSON tool arguments often arrive as an encoded string.
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return value
        if isinstance(decoded, (dict, list)):
            return json.dumps(self.scrub(decoded), ensure_ascii=False)
        return value

    def record(self, event, *, stage="runtime", payload=None, **fields):
        """加锁写入脱敏且有大小限制的事件，写入失败时停用文件日志。"""
        with self._lock:
            if self._stream is None:
                return
            try:
                self.seq += 1
                record = {"timestamp": datetime.now(timezone.utc).isoformat(),
                          "task_id": self.task_id, "seq": self.seq,
                          "event": event, "stage": stage, **fields}
                if payload is not None and self.content:
                    text = json.dumps(self.scrub(payload), ensure_ascii=False)
                    record.update(payload=text[:16000], payload_chars=len(text),
                                  payload_truncated=len(text) > 16000)
                record = self.scrub(record)
                encoded = json.dumps(record, ensure_ascii=False)
                if len(encoded.encode("utf-8")) > 96000:
                    record = {"timestamp": record["timestamp"], "task_id": self.task_id,
                              "seq": self.seq, "event": event, "stage": stage,
                              "record_truncated": True}
                    encoded = json.dumps(record)
                self._stream.write(encoded + "\n")
                self._stream.flush()
            except Exception:
                self._warn()
                self.close()

    def failure(self, event, exc, *, stage="runtime", reason=None, **fields):
        """提取有界异常链及诊断详情并脱敏记录，诊断失败不干扰原异常。"""
        try:
            chain = []
            seen = set()
            current = exc
            status_code = None
            details = []
            while current is not None and id(current) not in seen and len(chain) < 8:
                seen.add(id(current))
                candidate = getattr(current, "status_code", None)
                if status_code is None and type(candidate) is int:
                    status_code = candidate
                if self.content:
                    details.append({"type": type(current).__name__, "message": str(current)})
                chain.append({"type": type(current).__name__, "frames": [
                    {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                    for frame in traceback.extract_tb(current.__traceback__)[-12:]
                ]})
                current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
            # Exception text can contain response bodies and user/file data. Only
            # explicitly trusted validation reasons are admitted, never SDK messages.
            safe_reason = self.scrub(reason)[:500] if isinstance(reason, str) else None
            self.record(
                event, stage=stage, error_chain=chain, reason=safe_reason,
                status_code=status_code, payload={"exceptions": details} if details else None,
                **fields,
            )
        except Exception:
            self._warn()

    def request(self, operation, *, stage, provider, messages, attempt=1):
        """记录模型请求的开始、结束或失败信息，并保持原有返回与异常行为。"""
        metadata = {"provider": type(provider).__name__, "attempt": attempt}
        try:
            metadata.update(model=getattr(provider, "model", None), api=getattr(provider, "api", None))
            payload = {"messages": [message.as_dict() for message in messages]} if self.content else None
            self.record("request_begin", stage=stage, **metadata, payload=payload)
        except Exception:
            self._warn()
        start = time.monotonic()
        try:
            response = operation()
        except BaseException as exc:
            try:
                self.failure(
                    "request_failure", exc, stage=stage, **metadata,
                    retryable=bool(getattr(exc, "retryable", False)),
                    duration_seconds=time.monotonic() - start,
                )
            except Exception:
                self._warn()
            raise
        try:
            payload = {"message": response.message.as_dict()} if self.content else None
            self.record(
                "request_end", stage=stage, **metadata,
                duration_seconds=time.monotonic() - start,
                output_chars=len(response.message.content or ""),
                tool_call_count=len(response.message.tool_calls or []),
                payload=payload,
            )
        except Exception:
            self._warn()
        return response

    def close(self):
        """加锁关闭日志流，关闭失败仅发出尽力而为的警告。"""
        with self._lock:
            stream, self._stream = self._stream, None
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    self._warn()
