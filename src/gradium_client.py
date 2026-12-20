"""The only module that talks to the network (Gradium STT/TTS).

Every call passes the same gates, in order:
  mode is not OFFLINE -> live calls authorised -> API key present -> consent for
  custom audio -> text/audio limits -> credit budget -> bounded retries with a
  timeout. Provider exceptions are mapped to ErrorCode values; their text is
  never shown or stored. Results carry ResultOrigin.LIVE; cache reads carry
  ResultOrigin.CACHED.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np

from .config import Config, Secret
from .contracts import (ConsentRecord, ErrorCode, Mode, ResultOrigin, SourceType, Status, TranscriptResult,
                        TranscriptSegment, VoiceResponse)
from .security import (RETRYABLE, AuditLog, CreditBudget, GatewayError, Timer, classify_exception,
                       contains_sensitive, estimate_stt_credits, estimate_tts_credits, require_consent,
                       resolve_safe_path, user_message)

LIVE_CONFIRMATION = "I AUTHORIZE LIVE GRADIUM CALLS"
PROVIDER = "gradium"
EVAL_MAX_CHARS = 2_000

for _name in ("aiohttp", "aiohttp.client", "aiohttp.access", "websockets"):
    logging.getLogger(_name).setLevel(logging.WARNING)


@dataclass
class TTSOutput:
    response: VoiceResponse
    wav_bytes: bytes | None


class GradiumService:
    def __init__(self, config: Config, api_key: Secret | None, budget: CreditBudget | None = None,
                 audit: AuditLog | None = None, client_factory: Callable[[str, str], Any] | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.config = config
        self._key = api_key
        self.budget = budget or CreditBudget(config.gradium.session_credit_budget)
        self.audit = audit or AuditLog()
        self._factory = client_factory or _default_factory
        self._sleep = sleep
        self._client: Any = None
        self._live_authorized = False
        self.request_count = 0          # network attempts made; must stay 0 offline

    # ------------------------------------------------------------------ gates
    def authorize_live(self, confirmation: str) -> None:
        if self.config.mode is Mode.OFFLINE:
            raise GatewayError(ErrorCode.LIVE_NOT_AUTHORIZED, "Live calls are disabled in OFFLINE mode.")
        if confirmation != LIVE_CONFIRMATION:
            raise GatewayError(ErrorCode.LIVE_NOT_AUTHORIZED, "Live authorisation phrase did not match.")
        self._live_authorized = True

    @property
    def status(self) -> Status:
        if self.config.mode is Mode.OFFLINE or self._key is None:
            return Status.UNAVAILABLE
        return Status.AVAILABLE if self._live_authorized else Status.UNAVAILABLE

    def _check_live(self) -> None:
        if self.config.mode is Mode.OFFLINE or not self._live_authorized:
            raise GatewayError(ErrorCode.LIVE_NOT_AUTHORIZED, user_message(ErrorCode.LIVE_NOT_AUTHORIZED))
        if self._key is None:
            raise GatewayError(ErrorCode.MISSING_API_KEY, user_message(ErrorCode.MISSING_API_KEY))

    def _get_client(self) -> Any:
        if self._client is None:
            assert self._key is not None
            self._client = self._factory(self.config.gradium.base_url, self._key.reveal())
        return self._client

    async def _call(self, stage: str, estimate: float, fn: Callable[[Any], Awaitable[Any]]) -> tuple[Any, float, float]:
        """Run `fn(client)` with budget, timeout and bounded retries.

        Returns (result, latency_ms of the successful attempt, credits reserved).
        Credits stay reserved for failed attempts (conservative estimate).
        """
        s = self.config.gradium
        attempts = 1 + max(0, s.max_retries)
        reserved = 0.0
        last = ErrorCode.UNKNOWN
        for attempt in range(attempts):
            self.budget.reserve(estimate)
            reserved += estimate
            self.request_count += 1
            with Timer() as t:
                try:
                    result = await asyncio.wait_for(fn(self._get_client()), timeout=s.request_timeout_s)
                    ok = True
                except Exception as exc:  # noqa: BLE001 - mapped, never re-raised raw
                    ok, last = False, classify_exception(exc)
            if ok:
                self.audit.record(PROVIDER, stage, Status.AVAILABLE, t.ms, reserved)
                return result, t.ms, reserved
            self.audit.record(PROVIDER, stage, Status.FAILED, t.ms, estimate, last)
            if last not in RETRYABLE or attempt == attempts - 1:
                break
            await self._sleep(s.backoff_base_s * (2 ** attempt) + random.uniform(0, 0.25))
        raise GatewayError(last, user_message(last))

    # ------------------------------------------------------------------ TTS
    async def tts(self, text: str, voice_id: str, *, source: SourceType, consent: ConsentRecord | None = None,
                  allow_sensitive_eval_text: bool = False) -> TTSOutput:
        """Synthesise `text`. Guidance text is checked for sensitive data unless it is
        contest evaluation text (SourceType.EVALUATION) and the caller says so."""
        text = (text or "").strip()
        try:
            self._check_live()
            require_consent(consent, source, tts=True)
            if allow_sensitive_eval_text and source is not SourceType.EVALUATION:
                raise GatewayError(ErrorCode.UNSAFE_TEXT, "Sensitive text is only allowed for evaluation passages.")
            limit = EVAL_MAX_CHARS if source is SourceType.EVALUATION else self.config.gradium.tts_max_chars
            if not text or len(text) > limit:
                raise GatewayError(ErrorCode.INVALID_INPUT, "Text is empty or longer than the limit.")
            if not allow_sensitive_eval_text and contains_sensitive(text):
                raise GatewayError(ErrorCode.UNSAFE_TEXT, user_message(ErrorCode.UNSAFE_TEXT))
            if not voice_id or not voice_id.replace("_", "").replace("-", "").isalnum() or len(voice_id) > 64:
                raise GatewayError(ErrorCode.INVALID_INPUT, "Invalid voice id.")
            estimate = estimate_tts_credits(text, self.config.gradium.tts_credits_per_char)
            setup = {"voice_id": voice_id, "output_format": self.config.gradium.tts_output_format}

            async def run(client: Any) -> Any:
                return await client.tts(setup=setup, text=text)

            result, latency, credits = await self._call("tts", estimate, run)
            wav = bytes(getattr(result, "raw_data", b"") or b"")
            if not wav:
                raise GatewayError(ErrorCode.EMPTY_RESULT, user_message(ErrorCode.EMPTY_RESULT))
            resp = VoiceResponse(sanitized_text=text, normalized_text=text, generation_status=Status.AVAILABLE,
                                 origin=ResultOrigin.LIVE, voice_id=voice_id,
                                 sample_rate=getattr(result, "sample_rate", None),
                                 request_id=_safe_id(getattr(result, "request_id", None)),
                                 latency_ms=round(latency, 1), estimated_credits=credits)
            return TTSOutput(resp, wav)
        except GatewayError as err:
            resp = VoiceResponse(sanitized_text=text[:5_000], normalized_text=text[:5_000],
                                 generation_status=Status.FAILED if err.code not in (
                                     ErrorCode.MISSING_API_KEY, ErrorCode.LIVE_NOT_AUTHORIZED) else Status.UNAVAILABLE,
                                 origin=ResultOrigin.LIVE, voice_id=voice_id or None, error_code=err.code)
            return TTSOutput(resp, None)

    # ------------------------------------------------------------------ STT
    async def stt(self, pcm16_24k: np.ndarray, *, source: SourceType,
                  consent: ConsentRecord | None = None) -> TranscriptResult:
        """Transcribe 24 kHz mono int16 audio (the format the SDK requires for arrays)."""
        s = self.config.gradium
        try:
            self._check_live()
            require_consent(consent, source, stt=True)
            if not isinstance(pcm16_24k, np.ndarray) or pcm16_24k.dtype != np.int16 or pcm16_24k.ndim != 1:
                raise GatewayError(ErrorCode.INVALID_INPUT, "STT expects 1-D int16 PCM at 24 kHz.")
            duration = len(pcm16_24k) / s.stt_sample_rate
            if duration <= 0 or duration > self.config.limits.max_duration_s:
                raise GatewayError(ErrorCode.INVALID_INPUT, "Audio duration outside limits.")
            estimate = estimate_stt_credits(duration, s.stt_credits_per_second)

            async def run(client: Any) -> Any:
                setup = {"model_name": "default", "input_format": "pcm", "json_config": {"language": s.language}}
                return await client.stt(setup, pcm16_24k, sample_rate=s.stt_sample_rate)

            result, latency, credits = await self._call("stt", estimate, run)
            segs = []
            for seg in getattr(result, "text_with_timestamps", None) or []:
                start = max(0.0, float(getattr(seg, "start_s", 0.0) or 0.0))
                stop = max(start, float(getattr(seg, "stop_s", start) or start))
                segs.append(TranscriptSegment(text=str(getattr(seg, "text", ""))[:2_000], start_s=start, end_s=stop))
            text = str(getattr(result, "text", "") or "").strip()
            empty = not text
            return TranscriptResult(
                status=Status.INSUFFICIENT_EVIDENCE if empty else Status.AVAILABLE, transcript=text[:20_000],
                segments=tuple(segs), provider=PROVIDER, origin=ResultOrigin.LIVE,
                request_id=_safe_id(getattr(result, "request_id", None)), language=s.language,
                latency_ms=round(latency, 1), estimated_credits=credits,
                limitations=("Gradium returned no words.",) if empty else (),
                error_code=ErrorCode.EMPTY_RESULT if empty else ErrorCode.NONE)
        except GatewayError as err:
            unavailable = err.code in (ErrorCode.MISSING_API_KEY, ErrorCode.LIVE_NOT_AUTHORIZED)
            return TranscriptResult(status=Status.UNAVAILABLE if unavailable else Status.FAILED, transcript="",
                                    segments=(), provider=PROVIDER, origin=ResultOrigin.LIVE,
                                    limitations=(user_message(err.code),), error_code=err.code)

    # ------------------------------------------------------------------ account
    async def list_voices(self) -> list[dict[str, str]]:
        self._check_live()
        # voice_list() returns only the org's custom voices; the public catalog needs include_catalog
        raw, _, _ = await self._call("voices", 0.0, lambda c: c.voice_get(include_catalog=True))
        return normalize_voices(raw)

    async def credits(self) -> dict[str, float]:
        self._check_live()
        raw, _, _ = await self._call("credits", 0.0, lambda c: c.credits())
        return {k: float(v) for k, v in (raw or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _default_factory(base_url: str, api_key: str) -> Any:
    import gradium
    return gradium.GradiumClient(base_url=base_url, api_key=api_key)


def _safe_id(value: Any) -> str | None:
    if value is None:
        return None
    v = str(value)
    return v[:80] if all(ch.isalnum() or ch in "-_:." for ch in v) else None


def normalize_voices(raw: Any) -> list[dict[str, str]]:
    """Flatten the voice list (dict of categories or a list) to uid/name/language/category."""
    items: list[tuple[str, Any]] = []
    if isinstance(raw, dict):
        for cat, vals in raw.items():
            if isinstance(vals, list):
                items.extend((str(cat), v) for v in vals)
    elif isinstance(raw, list):
        items = [("", v) for v in raw]
    out = []
    for cat, v in items:
        if isinstance(v, dict) and v.get("uid"):
            out.append({"uid": str(v["uid"]), "name": str(v.get("name", ""))[:80],
                        "language": str(v.get("language", "") or ""), "category": cat})
    return out


def first_english_voice(voices: list[dict[str, str]]) -> dict[str, str] | None:
    for v in voices:
        if v["language"].lower().startswith("en"):
            return v
    return None


# ---------------------------------------------------------------------- cache
class ArtifactCache:
    """Stores approved, non-sensitive demo/evaluation artefacts. Never custom audio."""

    ALLOWED = {SourceType.DEMO_LIVE, SourceType.DEMO_CACHED, SourceType.EVALUATION}

    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def key(kind: str, **parts: str) -> str:
        blob = json.dumps({"kind": kind, **parts}, sort_keys=True).encode()
        return f"{kind}_{hashlib.sha256(blob).hexdigest()[:16]}"

    def _paths(self, key: str) -> tuple[Path, Path]:
        return resolve_safe_path(self.root, f"{key}.json"), resolve_safe_path(self.root, f"{key}.wav")

    def save_tts(self, key: str, out: TTSOutput, source: SourceType) -> None:
        if source not in self.ALLOWED:
            raise GatewayError(ErrorCode.INVALID_INPUT, "Custom results are never cached.")
        if out.wav_bytes is None or out.response.origin is not ResultOrigin.LIVE:
            raise GatewayError(ErrorCode.INVALID_INPUT, "Only successful live results can be cached.")
        meta_p, wav_p = self._paths(key)
        self.root.mkdir(parents=True, exist_ok=True)
        wav_p.write_bytes(out.wav_bytes)
        meta = {"kind": "tts", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "origin_when_created": "LIVE", "source": source.value, **out.response.to_dict(),
                "wav_sha256": hashlib.sha256(out.wav_bytes).hexdigest()}
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_tts(self, key: str) -> TTSOutput:
        meta_p, wav_p = self._paths(key)
        if not meta_p.is_file() or not wav_p.is_file():
            resp = VoiceResponse("", "", Status.UNAVAILABLE, ResultOrigin.CACHED, error_code=ErrorCode.CACHE_MISS)
            return TTSOutput(resp, None)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        wav = wav_p.read_bytes()
        if hashlib.sha256(wav).hexdigest() != meta.get("wav_sha256"):
            resp = VoiceResponse("", "", Status.FAILED, ResultOrigin.CACHED, error_code=ErrorCode.CACHE_MISS)
            return TTSOutput(resp, None)
        resp = VoiceResponse(sanitized_text=meta["sanitized_text"], normalized_text=meta["normalized_text"],
                             generation_status=Status.AVAILABLE, origin=ResultOrigin.CACHED,
                             voice_id=meta.get("voice_id"), audio_ref=wav_p.name, sample_rate=meta.get("sample_rate"),
                             verification_status=meta.get("verification_status", "NOT_RUN"),
                             request_id=meta.get("request_id"), latency_ms=meta.get("latency_ms"),
                             estimated_credits=0.0)
        return TTSOutput(resp, wav)

    def save_transcript(self, key: str, tr: TranscriptResult, source: SourceType) -> None:
        if source not in self.ALLOWED:
            raise GatewayError(ErrorCode.INVALID_INPUT, "Custom results are never cached.")
        if tr.origin is not ResultOrigin.LIVE or tr.status is not Status.AVAILABLE:
            raise GatewayError(ErrorCode.INVALID_INPUT, "Only successful live results can be cached.")
        meta_p, _ = self._paths(key)
        self.root.mkdir(parents=True, exist_ok=True)
        data = {"kind": "stt", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "origin_when_created": "LIVE", "source": source.value, **tr.to_dict()}
        meta_p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_transcript(self, key: str) -> TranscriptResult:
        meta_p, _ = self._paths(key)
        if not meta_p.is_file():
            return TranscriptResult(Status.UNAVAILABLE, "", (), PROVIDER, ResultOrigin.CACHED,
                                    error_code=ErrorCode.CACHE_MISS)
        d = json.loads(meta_p.read_text(encoding="utf-8"))
        segs = tuple(TranscriptSegment(s["text"], s["start_s"], s["end_s"]) for s in d.get("segments", []))
        return TranscriptResult(Status(d["status"]), d["transcript"], segs, PROVIDER, ResultOrigin.CACHED,
                                request_id=d.get("request_id"), language=d.get("language"),
                                latency_ms=d.get("latency_ms"), estimated_credits=0.0,
                                limitations=tuple(d.get("limitations", [])))


def notebook_audio(wav_bytes: bytes):
    """Return an IPython audio player for WAV bytes (renders inline in notebooks)."""
    from IPython.display import Audio
    return Audio(data=wav_bytes, autoplay=False)
