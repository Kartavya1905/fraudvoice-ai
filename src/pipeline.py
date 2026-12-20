"""End-to-end orchestration with per-stage failure isolation.

audio -> gateway/validation -> quality -> representations -> acoustic | STT
-> semantic -> fusion -> explanation -> guidance text -> (Gradium TTS + check)

OFFLINE: transcripts and guidance audio come from the approved cache and are
labelled CACHED; acoustic, semantic, fusion and explanation run locally.
LIVE/CUSTOM: Gradium is called through GradiumService (consent for CUSTOM).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audio import load_audio_bytes, prepare_representations
from .config import Config
from .contracts import (AudioMetadata, Authenticity, ConsentRecord, DetectorResult, ErrorCode, Mode, ResultOrigin,
                        RiskAssessment, SourceType, Status, TranscriptResult, VoiceResponse)
from .explainability import Explanation, explain
from .fusion import fuse
from .gradium_client import ArtifactCache, GradiumService, TTSOutput
from .security import AnalysisSlot, AuditLog, GatewayError, Timer, user_message
from .semantic import SemanticResult, analyze_transcript
from .voice_defense import GUIDANCE_VOICE, GuidanceOutput, compose_guidance, prepare_text, speak_guidance


@dataclass
class AnalysisResult:
    scenario_id: str | None
    source: SourceType
    metadata: AudioMetadata
    audio_wav: bytes                 # in memory only; never written for CUSTOM
    waveform_16k: Any                # np.ndarray for plotting (real samples)
    acoustic: DetectorResult
    transcript: TranscriptResult
    semantic: SemanticResult | None
    assessment: RiskAssessment
    explanation: Explanation
    guidance_mode: str
    guidance_text: str
    guidance: GuidanceOutput | None
    timings_ms: dict[str, float] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)


def transcript_cache_key(scenario_id: str) -> str:
    return f"stt_{scenario_id}"


def guidance_cache_key(normalized_text: str, voice_id: str = GUIDANCE_VOICE[0]) -> str:
    return ArtifactCache.key("guidance", voice=voice_id, text=normalized_text)


class FraudVoicePipeline:
    def __init__(self, config: Config, detector, service: GradiumService | None = None,
                 cache: ArtifactCache | None = None, audit: AuditLog | None = None) -> None:
        self.config = config
        self.detector = detector
        self.service = service
        self.cache = cache or ArtifactCache(config.artifacts_dir / "approved_demo_results")
        self.audit = audit or (service.audit if service else AuditLog())
        self._slot = AnalysisSlot(config.limits.max_concurrent_analyses)

    @property
    def live(self) -> bool:
        return self.config.mode is not Mode.OFFLINE and self.service is not None and \
            self.service.status is Status.AVAILABLE

    async def analyze(self, wav_bytes: bytes, *, source: SourceType, consent: ConsentRecord | None = None,
                      scenario_id: str | None = None, mode: str = "short", speak: bool = True, verify: bool = True,
                      save_to_cache: bool = False) -> AnalysisResult:
        if source is SourceType.CUSTOM and save_to_cache:
            raise GatewayError(ErrorCode.INVALID_INPUT, "Custom results are never cached.")
        with self._slot:
            timings: dict[str, float] = {}
            notices: list[str] = []
            with Timer() as t:
                audio = load_audio_bytes(wav_bytes, source, self.config, audio_id=scenario_id)
                prepare_representations(audio, self.config)
            timings["ingest"] = t.ms
            self.audit.record("pipeline", "ingest", Status.AVAILABLE, t.ms)

            # acoustic (local)
            with Timer() as t:
                try:
                    acoustic = self.detector.analyze(audio)
                except Exception:  # noqa: BLE001 - isolate stage failure
                    acoustic = DetectorResult(getattr(self.detector, "name", "acoustic"), self.detector.version, Status.FAILED,
                                              None, "none", Authenticity.UNAVAILABLE,
                                              ResultOrigin.LOCAL, limitations=("Acoustic analysis failed.",))
            timings["acoustic"] = t.ms
            self.audit.record("acoustic", "inference", acoustic.status, t.ms)

            # transcript
            with Timer() as t:
                transcript = await self._transcript(audio, source, consent, scenario_id, notices)
            timings["stt"] = t.ms
            if save_to_cache and transcript.origin is ResultOrigin.LIVE and transcript.status is Status.AVAILABLE and scenario_id:
                self.cache.save_transcript(transcript_cache_key(scenario_id), transcript, source)

            # semantic + fusion + explanation (local, deterministic)
            with Timer() as t:
                semantic = analyze_transcript(transcript.transcript, transcript.segments) \
                    if transcript.status in (Status.AVAILABLE, Status.INSUFFICIENT_EVIDENCE) else None
                assessment = fuse(acoustic, transcript, semantic, audio.metadata.quality_status)
                explanation = explain(assessment)
            timings["semantic_fusion"] = t.ms
            self.audit.record("fusion", "decision", Status.AVAILABLE, t.ms)

            text, critical = compose_guidance(assessment, mode)
            guidance = None
            if speak:
                with Timer() as t:
                    guidance = await self._guidance(text, critical, source, consent, verify, save_to_cache, notices)
                timings["guidance"] = t.ms
            return AnalysisResult(scenario_id, source, audio.metadata, wav_bytes,
                                  audio.representations["acoustic"], acoustic, transcript, semantic, assessment,
                                  explanation, mode, text, guidance, timings, notices)

    async def _transcript(self, audio, source, consent, scenario_id, notices) -> TranscriptResult:
        if self.live:
            return await self.service.stt(audio.representations["stt_pcm16"], source=source, consent=consent)
        if scenario_id and source in (SourceType.DEMO_CACHED, SourceType.DEMO_LIVE, SourceType.EVALUATION):
            cached = self.cache.load_transcript(transcript_cache_key(scenario_id))
            if cached.status is Status.UNAVAILABLE:
                notices.append(user_message(ErrorCode.CACHE_MISS))
            return cached
        notices.append(user_message(ErrorCode.LIVE_NOT_AUTHORIZED))
        return TranscriptResult(Status.UNAVAILABLE, "", (), "gradium", ResultOrigin.LIVE,
                                limitations=("Speech-to-text needs live Gradium access.",),
                                error_code=ErrorCode.LIVE_NOT_AUTHORIZED)

    async def _guidance(self, text, critical, source, consent, verify, save_to_cache, notices) -> GuidanceOutput:
        sanitized, normalized = prepare_text(text)
        if self.live:
            out = await speak_guidance(self.service, text, critical, source=source, consent=consent, verify=verify)
            if save_to_cache and out.wav_bytes is not None and source is not SourceType.CUSTOM:
                self.cache.save_tts(guidance_cache_key(normalized), TTSOutput(out.response, out.wav_bytes), source)
            if out.written_fallback:
                notices.append("Spoken guidance withheld; showing written guidance instead.")
            return out
        cached = self.cache.load_tts(guidance_cache_key(normalized))
        if cached.wav_bytes is None:
            notices.append("No cached spoken guidance for this result; written guidance shown.")
            return GuidanceOutput(VoiceResponse(sanitized, normalized, Status.UNAVAILABLE, ResultOrigin.CACHED,
                                                error_code=ErrorCode.CACHE_MISS), None, written_fallback=True)
        return GuidanceOutput(cached.response, cached.wav_bytes)

    def reset_session(self) -> None:
        """Clear in-memory audit data. Results are owned by the caller and should be dropped too."""
        self.audit.clear()
        from .security import cleanup_all_temp_dirs
        cleanup_all_temp_dirs()
