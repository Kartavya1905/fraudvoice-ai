"""Security and privacy gateway: consent, budgets, redaction, safe errors,
safe paths, private temp storage, audit events and concurrency limits."""
from __future__ import annotations

import asyncio
import atexit
import html
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePath

from .contracts import AuditEvent, ConsentRecord, ErrorCode, SourceType, Status


# --------------------------------------------------------------------------- errors
class GatewayError(Exception):
    """Raised by the gateway. `code` is safe to show; the message is fixed text."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


USER_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.MISSING_API_KEY: "No Gradium API key is configured. Offline mode still works.",
    ErrorCode.AUTH_FAILED: "Gradium rejected the API key, or the plan limit was reached.",
    ErrorCode.RATE_LIMITED: "Gradium is limiting requests right now. Try again shortly.",
    ErrorCode.INSUFFICIENT_CREDITS: "The Gradium account does not have enough credits.",
    ErrorCode.BUDGET_EXCEEDED: "This request would exceed the session credit budget.",
    ErrorCode.CONSENT_REQUIRED: "Consent is required before this audio can be sent to Gradium.",
    ErrorCode.LIVE_NOT_AUTHORIZED: "Live Gradium calls are not authorised in this run.",
    ErrorCode.TIMEOUT: "The request to Gradium timed out.",
    ErrorCode.NETWORK_ERROR: "Could not reach Gradium (network error).",
    ErrorCode.SERVICE_ERROR: "Gradium returned a service error.",
    ErrorCode.INVALID_INPUT: "The request was rejected as invalid.",
    ErrorCode.INVALID_AUDIO: "The audio file was rejected by validation.",
    ErrorCode.UNSAFE_TEXT: "The text contained data that must not be sent or spoken.",
    ErrorCode.EMPTY_RESULT: "The service returned an empty result.",
    ErrorCode.CACHE_MISS: "The cached artefact is missing.",
    ErrorCode.MODEL_UNAVAILABLE: "The detection model is not available.",
    ErrorCode.BUSY: "Another analysis is already running.",
    ErrorCode.UNKNOWN: "An unexpected error occurred.",
}


def user_message(code: ErrorCode) -> str:
    return USER_MESSAGES.get(code, USER_MESSAGES[ErrorCode.UNKNOWN])


RETRYABLE = {ErrorCode.TIMEOUT, ErrorCode.NETWORK_ERROR, ErrorCode.SERVICE_ERROR, ErrorCode.RATE_LIMITED}


def classify_exception(exc: BaseException) -> ErrorCode:
    """Map any provider/library exception to an ErrorCode without exposing its text."""
    if isinstance(exc, GatewayError):
        return exc.code
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ErrorCode.TIMEOUT
    status = getattr(exc, "status", None)  # aiohttp.ClientResponseError
    if isinstance(status, int):
        if status in (401, 403):
            return ErrorCode.AUTH_FAILED
        if status == 402:
            return ErrorCode.INSUFFICIENT_CREDITS
        if status == 429:
            return ErrorCode.RATE_LIMITED
        if status >= 500:
            return ErrorCode.SERVICE_ERROR
        if 400 <= status < 500:
            return ErrorCode.INVALID_INPUT
    text = str(exc).lower()
    if "credit" in text and ("insufficient" in text or "not enough" in text or "exhaust" in text):
        return ErrorCode.INSUFFICIENT_CREDITS
    if "concurren" in text or "rate limit" in text or "too many" in text:
        return ErrorCode.RATE_LIMITED
    if "1008" in text or "api key" in text or "api-key" in text or "unauthor" in text or "revoked" in text:
        return ErrorCode.AUTH_FAILED
    if "1011" in text or "internal" in text:
        return ErrorCode.SERVICE_ERROR
    try:
        import aiohttp  # optional at import time
        if isinstance(exc, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)):
            return ErrorCode.NETWORK_ERROR
    except ImportError:  # pragma: no cover
        pass
    if isinstance(exc, (ConnectionError, OSError)):
        return ErrorCode.NETWORK_ERROR
    if isinstance(exc, ValueError):
        return ErrorCode.INVALID_INPUT
    return ErrorCode.UNKNOWN


# --------------------------------------------------------------------------- redaction
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SECRET", re.compile(r"\b(?:gd|gsk|sk|pk)_[A-Za-z0-9_\-]{8,}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)),
    ("NUMBER", re.compile(r"(?<![\w])(?:\+?\d[\d\s().\-]{2,}\d)(?![\w])")),
    ("TOKEN", re.compile(r"\b[A-Za-z0-9+/=_\-]{32,}\b")),
]
_DIGITS = re.compile(r"\d")


def redact_text(text: str) -> str:
    """Remove secrets, emails, URLs, long digit runs (phones, cards, codes) and long tokens."""
    if not text:
        return ""
    out = text
    for label, pattern in _PATTERNS:
        if label == "NUMBER":
            out = pattern.sub(lambda m: f"[{label}]" if len(_DIGITS.findall(m.group())) >= 4 else m.group(), out)
        else:
            out = pattern.sub(f"[{label}]", out)
    return out


def contains_sensitive(text: str) -> bool:
    return redact_text(text) != text


def safe_html(text: object) -> str:
    """Escape untrusted text for notebook HTML."""
    return html.escape("" if text is None else str(text), quote=True)


# --------------------------------------------------------------------------- consent
def require_consent(consent: ConsentRecord | None, source: SourceType, *, stt: bool = False, tts: bool = False) -> None:
    """Custom audio may reach Gradium only with matching, explicit consent.

    Project-owned demo and evaluation material is cleared by the data policy.
    """
    if source is not SourceType.CUSTOM:
        return
    if consent is None or consent.source_type is not SourceType.CUSTOM:
        raise GatewayError(ErrorCode.CONSENT_REQUIRED, user_message(ErrorCode.CONSENT_REQUIRED))
    if (stt and not consent.allow_external_stt) or (tts and not consent.allow_external_tts):
        raise GatewayError(ErrorCode.CONSENT_REQUIRED, user_message(ErrorCode.CONSENT_REQUIRED))


def grant_consent(source: SourceType, *, stt: bool, tts: bool) -> ConsentRecord:
    return ConsentRecord(source_type=source, allow_external_stt=stt, allow_external_tts=tts,
                         granted_at=datetime.now(timezone.utc).isoformat())


# --------------------------------------------------------------------------- credits
class CreditBudget:
    """Session-level estimate of Gradium spend. Not the authoritative balance."""

    def __init__(self, limit: int) -> None:
        if limit < 0:
            raise ValueError("budget must be non-negative")
        self.limit = limit
        self.spent = 0.0
        self._lock = threading.Lock()

    @property
    def remaining(self) -> float:
        return max(0.0, self.limit - self.spent)

    def reserve(self, estimate: float) -> None:
        if not math.isfinite(estimate) or estimate < 0:
            raise ValueError("invalid estimate")
        with self._lock:
            if self.spent + estimate > self.limit:
                raise GatewayError(ErrorCode.BUDGET_EXCEEDED, user_message(ErrorCode.BUDGET_EXCEEDED))
            self.spent += estimate

    def refund(self, estimate: float) -> None:
        with self._lock:
            self.spent = max(0.0, self.spent - estimate)


def estimate_tts_credits(text: str, per_char: float = 1.0) -> float:
    return float(len(text)) * per_char


def estimate_stt_credits(duration_s: float, per_second: float = 2.0) -> float:
    return float(math.ceil(max(0.0, duration_s) * per_second))


# --------------------------------------------------------------------------- audit
class AuditLog:
    """In-memory audit trail of stages, statuses, timings and credit estimates only."""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    def record(self, component: str, stage: str, status: Status, duration_ms: float,
               estimated_credits: float = 0.0, error: ErrorCode = ErrorCode.NONE) -> AuditEvent:
        event = AuditEvent(event_id=uuid.uuid4().hex[:12],
                           timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           component=component, stage=stage, status=status,
                           duration_ms=round(max(0.0, duration_ms), 2),
                           estimated_credits=estimated_credits, error_category=error)
        self.events.append(event)
        return event

    def clear(self) -> None:
        self.events.clear()


class Timer:
    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.ms = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000.0


# --------------------------------------------------------------------------- paths
def resolve_safe_path(base: Path, relative: str) -> Path:
    """Resolve `relative` inside `base`; reject absolute paths, drives, '..' and escapes."""
    if not isinstance(relative, str) or not relative or "\x00" in relative or len(relative) > 255:
        raise GatewayError(ErrorCode.INVALID_INPUT, "Invalid file name.")
    pure = PurePath(relative.replace("\\", "/"))
    if pure.is_absolute() or pure.drive or relative.startswith(("/", "\\")) or ":" in relative:
        raise GatewayError(ErrorCode.INVALID_INPUT, "Absolute paths are not allowed.")
    if any(part in ("..", "") for part in pure.parts):
        raise GatewayError(ErrorCode.INVALID_INPUT, "Path traversal is not allowed.")
    base_resolved = base.resolve()
    target = (base_resolved / pure).resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise GatewayError(ErrorCode.INVALID_INPUT, "Path escapes the allowed folder.")
    return target


# --------------------------------------------------------------------------- temp storage
_ACTIVE_TEMP_DIRS: set[str] = set()


class SecureTempDir:
    """Private temporary folder, random file names, removed on exit (success or failure)."""

    def __init__(self) -> None:
        self.path: Path | None = None

    def __enter__(self) -> "SecureTempDir":
        self.path = Path(tempfile.mkdtemp(prefix="fraudvoice_"))
        try:
            os.chmod(self.path, 0o700)
        except OSError:  # pragma: no cover - best effort on Windows
            pass
        _ACTIVE_TEMP_DIRS.add(str(self.path))
        return self

    def write_bytes(self, data: bytes, suffix: str = ".bin") -> Path:
        if self.path is None:
            raise RuntimeError("temp dir not open")
        if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
            raise GatewayError(ErrorCode.INVALID_INPUT, "Invalid suffix.")
        target = self.path / f"{uuid.uuid4().hex}{suffix}"
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return target

    def cleanup(self) -> None:
        if self.path is not None:
            shutil.rmtree(self.path, ignore_errors=True)
            _ACTIVE_TEMP_DIRS.discard(str(self.path))
            self.path = None

    def __exit__(self, *exc: object) -> None:
        self.cleanup()


def cleanup_all_temp_dirs() -> int:
    count = 0
    for p in list(_ACTIVE_TEMP_DIRS):
        shutil.rmtree(p, ignore_errors=True)
        _ACTIVE_TEMP_DIRS.discard(p)
        count += 1
    return count


atexit.register(cleanup_all_temp_dirs)


# --------------------------------------------------------------------------- concurrency
class AnalysisSlot:
    """Allows at most `limit` concurrent analyses; refuses instead of queueing."""

    def __init__(self, limit: int = 1) -> None:
        self._sem = threading.BoundedSemaphore(limit)

    def __enter__(self) -> "AnalysisSlot":
        if not self._sem.acquire(blocking=False):
            raise GatewayError(ErrorCode.BUSY, user_message(ErrorCode.BUSY))
        return self

    def __exit__(self, *exc: object) -> None:
        self._sem.release()
