"""Typed data contracts shared by every FraudVoice component.

All records are frozen dataclasses; status values are str enums so results
serialise cleanly to JSON. Validation happens in __post_init__ so an invalid
record can never be constructed.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

MAX_TEXT = 20_000


class Status(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"
    DEGRADED = "DEGRADED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class Mode(str, Enum):
    OFFLINE = "OFFLINE"  # default: cached artefacts, no network
    LIVE = "LIVE"        # approved demo audio through live Gradium
    CUSTOM = "CUSTOM"    # user-supplied audio, consent-gated


class SourceType(str, Enum):
    DEMO_CACHED = "DEMO_CACHED"
    DEMO_LIVE = "DEMO_LIVE"
    CUSTOM = "CUSTOM"
    EVALUATION = "EVALUATION"


class ResultOrigin(str, Enum):
    LIVE = "LIVE"
    CACHED = "CACHED"
    MOCK = "MOCK"
    LOCAL = "LOCAL"  # computed in this run without any external service


class QualityStatus(str, Enum):
    GOOD = "GOOD"
    FAIR = "FAIR"
    POOR = "POOR"
    UNUSABLE = "UNUSABLE"


class Authenticity(str, Enum):
    LIKELY_BONAFIDE = "LIKELY_BONAFIDE"
    LIKELY_SYNTHETIC = "LIKELY_SYNTHETIC"
    UNCERTAIN = "UNCERTAIN"
    UNAVAILABLE = "UNAVAILABLE"


class SemanticRisk(str, Enum):
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    UNAVAILABLE = "UNAVAILABLE"


class CautionLevel(str, Enum):
    LOW_RISK = "LOW_RISK"
    CAUTION = "CAUTION"
    HIGH_RISK = "HIGH_RISK"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    ANALYSIS_UNAVAILABLE = "ANALYSIS_UNAVAILABLE"


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ErrorCode(str, Enum):
    NONE = "NONE"
    MISSING_API_KEY = "MISSING_API_KEY"
    AUTH_FAILED = "AUTH_FAILED"
    RATE_LIMITED = "RATE_LIMITED"
    INSUFFICIENT_CREDITS = "INSUFFICIENT_CREDITS"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    CONSENT_REQUIRED = "CONSENT_REQUIRED"
    LIVE_NOT_AUTHORIZED = "LIVE_NOT_AUTHORIZED"
    TIMEOUT = "TIMEOUT"
    NETWORK_ERROR = "NETWORK_ERROR"
    SERVICE_ERROR = "SERVICE_ERROR"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_AUDIO = "INVALID_AUDIO"
    UNSAFE_TEXT = "UNSAFE_TEXT"
    EMPTY_RESULT = "EMPTY_RESULT"
    CACHE_MISS = "CACHE_MISS"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    BUSY = "BUSY"
    UNKNOWN = "UNKNOWN"


def _check_ratio(name: str, value: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be a finite ratio in [0, 1]")


def _check_nonneg(name: str, value: float | None) -> None:
    if value is None:
        return
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be a finite non-negative number")


def _check_text(name: str, value: str | None, limit: int = MAX_TEXT) -> None:
    if value is not None and len(value) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")


class _Record:
    def to_dict(self) -> dict[str, Any]:
        def conv(v: Any) -> Any:
            if isinstance(v, Enum):
                return v.value
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v
        return conv(asdict(self))  # type: ignore[arg-type]


@dataclass(frozen=True)
class AudioMetadata(_Record):
    audio_id: str
    source_type: SourceType
    duration_seconds: float
    sample_rate: int
    channels: int
    file_size: int
    detected_format: str
    clipping_ratio: float
    silence_ratio: float
    rms_dbfs: float
    speech_seconds: float
    quality_status: QualityStatus
    quality_notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_nonneg("duration_seconds", self.duration_seconds)
        _check_nonneg("speech_seconds", self.speech_seconds)
        _check_ratio("clipping_ratio", self.clipping_ratio)
        _check_ratio("silence_ratio", self.silence_ratio)
        if self.sample_rate <= 0 or self.channels <= 0 or self.file_size < 0:
            raise ValueError("invalid audio format fields")
        if not math.isfinite(self.rms_dbfs):
            raise ValueError("rms_dbfs must be finite")


@dataclass(frozen=True)
class TranscriptSegment(_Record):
    text: str
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        _check_nonneg("start_s", self.start_s)
        _check_nonneg("end_s", self.end_s)
        if self.end_s < self.start_s:
            raise ValueError("segment end before start")
        _check_text("text", self.text, 2_000)


@dataclass(frozen=True)
class TranscriptResult(_Record):
    status: Status
    transcript: str
    segments: tuple[TranscriptSegment, ...]
    provider: str
    origin: ResultOrigin
    request_id: str | None = None
    language: str | None = None
    latency_ms: float | None = None
    estimated_credits: float = 0.0
    limitations: tuple[str, ...] = ()
    error_code: ErrorCode = ErrorCode.NONE

    def __post_init__(self) -> None:
        _check_text("transcript", self.transcript)
        _check_nonneg("latency_ms", self.latency_ms)
        _check_nonneg("estimated_credits", self.estimated_credits)


@dataclass(frozen=True)
class EvidenceItem(_Record):
    evidence_id: str
    source_component: str
    category: str
    severity: Severity
    redacted_description: str
    timestamp_start: float | None = None
    timestamp_end: float | None = None
    supporting_context: str = ""
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_nonneg("timestamp_start", self.timestamp_start)
        _check_nonneg("timestamp_end", self.timestamp_end)
        if (self.timestamp_start is not None and self.timestamp_end is not None
                and self.timestamp_end < self.timestamp_start):
            raise ValueError("evidence end before start")
        _check_text("redacted_description", self.redacted_description, 1_000)
        _check_text("supporting_context", self.supporting_context, 1_000)


@dataclass(frozen=True)
class DetectorResult(_Record):
    detector_name: str
    detector_version: str
    status: Status
    score: float | None
    score_type: str
    classification: Authenticity
    origin: ResultOrigin
    segment_scores: tuple[float, ...] = ()
    evidence: tuple[EvidenceItem, ...] = ()
    quality: QualityStatus | None = None
    limitations: tuple[str, ...] = ()
    latency_ms: float | None = None

    def __post_init__(self) -> None:
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("score must be finite")
        if any(not math.isfinite(s) for s in self.segment_scores):
            raise ValueError("segment scores must be finite")
        if self.status is not Status.AVAILABLE and self.score is not None and self.status is not Status.DEGRADED:
            raise ValueError("a failed or unavailable detector cannot carry a score")
        _check_nonneg("latency_ms", self.latency_ms)


@dataclass(frozen=True)
class RiskAssessment(_Record):
    analysis_id: str
    authenticity_status: Authenticity
    semantic_risk: SemanticRisk
    caution_level: CautionLevel
    confidence_status: str
    policy_rule_id: str
    evidence_items: tuple[EvidenceItem, ...] = ()
    available_detectors: tuple[str, ...] = ()
    unavailable_detectors: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    recommended_actions: tuple[str, ...] = ()


@dataclass(frozen=True)
class VoiceResponse(_Record):
    sanitized_text: str
    normalized_text: str
    generation_status: Status
    origin: ResultOrigin
    voice_id: str | None = None
    audio_ref: str | None = None
    sample_rate: int | None = None
    verification_status: str = "NOT_RUN"
    request_id: str | None = None
    latency_ms: float | None = None
    estimated_credits: float = 0.0
    error_code: ErrorCode = ErrorCode.NONE

    def __post_init__(self) -> None:
        _check_text("sanitized_text", self.sanitized_text, 5_000)
        _check_text("normalized_text", self.normalized_text, 5_000)
        _check_nonneg("latency_ms", self.latency_ms)
        _check_nonneg("estimated_credits", self.estimated_credits)


@dataclass(frozen=True)
class AuditEvent(_Record):
    """Operational record. Deliberately has no free-text field."""
    event_id: str
    timestamp: str
    component: str
    stage: str
    status: Status
    duration_ms: float
    estimated_credits: float = 0.0
    error_category: ErrorCode = ErrorCode.NONE

    def __post_init__(self) -> None:
        for name in ("component", "stage"):
            value = getattr(self, name)
            if not (value.replace("_", "").isalnum() and len(value) <= 40):
                raise ValueError(f"{name} must be a short identifier")
        _check_nonneg("duration_ms", self.duration_ms)
        _check_nonneg("estimated_credits", self.estimated_credits)


@dataclass(frozen=True)
class ConsentRecord(_Record):
    """In-memory consent. Never persisted."""
    source_type: SourceType
    allow_external_stt: bool = False
    allow_external_tts: bool = False
    granted_at: str | None = None


@dataclass
class AudioInput:
    """Decoded, validated audio held in memory for one analysis."""
    metadata: AudioMetadata
    samples: Any  # np.ndarray float32 mono in [-1, 1]
    sample_rate: int
    representations: dict[str, Any] = field(default_factory=dict)
