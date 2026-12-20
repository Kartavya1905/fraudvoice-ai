"""Acoustic authenticity engine: genuine AASIST-L inference.

Score = AASIST's bona-fide logit (`out[:, 1]`, as in the official
`produce_evaluation_file`). It is an UNCALIBRATED logit: higher means "more
like the bona-fide speech AASIST-L was trained on". It is never presented as
a probability. Thresholds come only from the dev split
(`models/acoustic_thresholds.json`); without them every clip is UNCERTAIN.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .audio import make_windows
from .config import Config
from .contracts import (AudioInput, Authenticity, DetectorResult, EvidenceItem, QualityStatus, ResultOrigin,
                        Severity, Status)

DETECTOR_NAME = "AASIST-L"
AASIST_L_CONFIG = {"architecture": "AASIST", "nb_samp": 64600, "first_conv": 128,
                   "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]], "gat_dims": [24, 32],
                   "pool_ratios": [0.4, 0.5, 0.7, 0.5], "temperatures": [2.0, 2.0, 100.0, 100.0]}
WEIGHTS_SHA256 = "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a"
SCORE_TYPE = "uncalibrated_bonafide_logit"
MAX_BATCH = 8

BASE_LIMITATIONS = (
    "AASIST-L was trained on ASVspoof 2019 LA (2019-era attacks); modern TTS is an unseen generator.",
    "The score is an uncalibrated logit, not a probability of synthetic speech or of fraud.",
    "Authenticity says nothing about identity or intent.",
)


class AcousticDetector:
    def __init__(self, config: Config, weights_path: Path | None = None, thresholds_path: Path | None = None) -> None:
        self.config = config
        root = config.project_root
        self.weights_path = weights_path or root / "models" / "AASIST-L.pth"
        self.thresholds_path = thresholds_path or root / "models" / "acoustic_thresholds.json"
        self.model = None
        self.status = Status.UNAVAILABLE
        self.unavailable_reason = "not loaded"
        self.thresholds: dict | None = None
        self.version = f"clovaai/aasist AASIST-L sha256:{WEIGHTS_SHA256[:12]}"

    # ------------------------------------------------------------------ loading
    def load(self) -> Status:
        try:
            import torch
            from .aasist_model import Model
        except Exception:  # noqa: BLE001 - torch missing or broken
            self.unavailable_reason = "PyTorch is not installed in this environment."
            return self.status
        if not self.weights_path.is_file():
            self.unavailable_reason = "Model weights file is missing."
            return self.status
        blob = self.weights_path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != WEIGHTS_SHA256:
            self.unavailable_reason = "Model weights hash does not match the pinned official file."
            return self.status
        try:
            state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            model = Model(AASIST_L_CONFIG)
            model.load_state_dict(state, strict=True)
            model.eval()
        except Exception:  # noqa: BLE001
            self.unavailable_reason = "Model failed to load."
            return self.status
        self.model = model
        self.status = Status.AVAILABLE
        self.unavailable_reason = ""
        if self.thresholds_path.is_file():
            t = json.loads(self.thresholds_path.read_text(encoding="utf-8"))
            if t.get("detector") == DETECTOR_NAME and t.get("weights_sha256") == WEIGHTS_SHA256:
                self.thresholds = t
        return self.status

    # ------------------------------------------------------------------ inference
    def score_windows(self, x16: np.ndarray) -> tuple[list[float], list[tuple[float, float]]]:
        """Return per-window bona-fide logits and window (start_s, end_s)."""
        import torch
        if self.model is None:
            raise RuntimeError("model not loaded")
        wins = make_windows(x16.astype(np.float32), self.config.acoustic.sample_rate, self.config.acoustic)
        scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(wins), MAX_BATCH):
                batch = torch.from_numpy(np.stack([w.samples for w in wins[i:i + MAX_BATCH]]).astype(np.float32))
                _, out = self.model(batch)
                scores.extend(float(v) for v in out[:, 1].cpu().numpy())
        return scores, [(w.start_s, w.end_s) for w in wins]

    def classify(self, score: float) -> Authenticity:
        t = self.thresholds
        if not t or not t.get("usable", False):
            return Authenticity.UNCERTAIN
        if score <= t["spoof_below"]:
            return Authenticity.LIKELY_SYNTHETIC
        if score >= t["bonafide_above"]:
            return Authenticity.LIKELY_BONAFIDE
        return Authenticity.UNCERTAIN

    def analyze(self, audio: AudioInput) -> DetectorResult:
        q = audio.metadata.quality_status
        if self.status is not Status.AVAILABLE:
            return DetectorResult(DETECTOR_NAME, self.version, Status.UNAVAILABLE, None, SCORE_TYPE,
                                  Authenticity.UNAVAILABLE, ResultOrigin.LOCAL, quality=q,
                                  limitations=(self.unavailable_reason,) + BASE_LIMITATIONS)
        if q is QualityStatus.UNUSABLE:
            return DetectorResult(DETECTOR_NAME, self.version, Status.INSUFFICIENT_EVIDENCE, None, SCORE_TYPE,
                                  Authenticity.UNCERTAIN, ResultOrigin.LOCAL, quality=q,
                                  limitations=("Audio quality too low for an acoustic assessment.",) + BASE_LIMITATIONS)
        x16 = audio.representations.get("acoustic")
        if x16 is None:
            raise ValueError("prepare_representations() must run first")
        t0 = time.perf_counter()
        seg_scores, spans = self.score_windows(x16)
        latency = (time.perf_counter() - t0) * 1000
        score = float(np.median(seg_scores))
        cls = self.classify(score)
        limitations = list(BASE_LIMITATIONS)
        status = Status.AVAILABLE
        if not self.thresholds or not self.thresholds.get("usable", False):
            limitations.insert(0, "No reliable dev-split thresholds: authenticity is reported as UNCERTAIN.")
            status = Status.DEGRADED
        if q is QualityStatus.POOR:
            limitations.insert(0, "Poor audio quality: acoustic result downgraded to UNCERTAIN.")
            cls, status = Authenticity.UNCERTAIN, Status.DEGRADED
        evidence: tuple[EvidenceItem, ...] = ()
        if cls is Authenticity.LIKELY_SYNTHETIC:
            i = int(np.argmin(seg_scores))
            evidence = (EvidenceItem(
                evidence_id="ac-1", source_component="acoustic", category="synthetic_speech_indicators",
                severity=Severity.MEDIUM,
                redacted_description="Acoustic model found speech patterns typical of synthetic or converted voices.",
                timestamp_start=round(spans[i][0], 2), timestamp_end=round(min(spans[i][1], audio.metadata.duration_seconds), 2),
                supporting_context=f"Lowest window score {seg_scores[i]:.2f} (uncalibrated)",
                limitations=("Synthetic speech alone does not mean fraud.",)),)
        return DetectorResult(DETECTOR_NAME, self.version, status, round(score, 4), SCORE_TYPE, cls,
                              ResultOrigin.LOCAL, segment_scores=tuple(round(s, 4) for s in seg_scores),
                              evidence=evidence, quality=q, limitations=tuple(limitations),
                              latency_ms=round(latency, 1))
