"""FraudVoice AI-voice detector: a small CNN trained in this project
(scripts/train_voice_detector.py) to tell human speech from TTS speech.

Input: 16 kHz mono audio. Features: log energy in 64 linear-frequency bands
(25 ms window, 10 ms hop), mean-normalised per crop. The model scores 2 s
windows (1 s hop); the clip probability is the mean of the window
probabilities. It is a trained model, not a heuristic, and its limits are
measured on held-out speakers, held-out voices and an unseen TTS engine
(models/voice_detector_report.json).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .config import Config
from .contracts import (AudioInput, Authenticity, DetectorResult, EvidenceItem, QualityStatus, ResultOrigin,
                        Severity, Status)

DETECTOR_NAME = "FraudVoice-CNN"
SCORE_TYPE = "probability_ai_generated"
SR = 16_000
N_FFT, WIN, HOP, BANDS = 512, 400, 160, 64
CROP_S, HOP_S = 2.0, 1.0
WEIGHTS = "voice_detector.pt"
REPORT = "voice_detector_report.json"

BASE_LIMITATIONS = (
    "Trained on Gradium voices, two Windows voices are only in the test, and human speech is "
    "LibriSpeech audiobook recordings (8 speakers); other TTS engines and microphones may score differently.",
    "An AI-generated voice is not proof of fraud, and a human voice is not proof of safety.",
)


def band_matrix() -> np.ndarray:
    """(BANDS, N_FFT//2+1) averaging matrix: equal-width linear bands over 0-8 kHz."""
    nbin = N_FFT // 2 + 1
    edges = np.linspace(0, nbin, BANDS + 1).astype(int)
    m = np.zeros((BANDS, nbin), dtype=np.float32)
    for i in range(BANDS):
        m[i, edges[i]:max(edges[i + 1], edges[i] + 1)] = 1.0
    return m / m.sum(1, keepdims=True)


def build_model():
    import torch
    import torch.nn as nn

    def block(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.MaxPool2d(2))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(block(1, 16), block(16, 32), block(32, 48), block(48, 64))
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(128, 1)

        def forward(self, feats):  # feats: (B, BANDS, T)
            h = self.body(feats.unsqueeze(1))
            h = h.flatten(2)
            h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
            return self.head(self.drop(h)).squeeze(-1)

    return Net()


class FeatureExtractor:
    def __init__(self) -> None:
        import torch
        self.torch = torch
        self.window = torch.hann_window(WIN)
        self.bands = torch.from_numpy(band_matrix())

    def __call__(self, wave):
        """wave: torch (B, N) float32 at 16 kHz -> (B, BANDS, T) log-band energies, mean-normalised."""
        torch = self.torch
        spec = torch.stft(wave, N_FFT, HOP, WIN, self.window, center=True, return_complex=True)
        power = spec.real ** 2 + spec.imag ** 2
        feats = torch.log(torch.einsum("kf,bft->bkt", self.bands, power) + 1e-8)
        return feats - feats.mean(dim=2, keepdim=True)


def crops(x: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """2 s windows with 1 s hop (the last one aligned to the end); short clips are tiled."""
    n, hop = int(CROP_S * SR), int(HOP_S * SR)
    x = x.astype(np.float32)
    if len(x) < n:
        reps = int(np.ceil(n / max(len(x), 1)))
        return np.tile(x, reps)[:n][None, :], [(0.0, len(x) / SR)]
    starts = list(range(0, len(x) - n + 1, hop))
    if starts[-1] != len(x) - n:
        starts.append(len(x) - n)
    return np.stack([x[s:s + n] for s in starts]), [(s / SR, (s + n) / SR) for s in starts]


class VoiceDetector:
    def __init__(self, config: Config, model_dir: Path | None = None) -> None:
        self.config = config
        self.model_dir = model_dir or config.project_root / "models"
        self.model = None
        self.features = None
        self.report: dict | None = None
        self.status = Status.UNAVAILABLE
        self.unavailable_reason = "not loaded"
        self.version = DETECTOR_NAME
        self.name = DETECTOR_NAME

    def load(self) -> Status:
        try:
            import torch
        except Exception:  # noqa: BLE001
            self.unavailable_reason = "PyTorch is not installed in this environment."
            return self.status
        wpath, rpath = self.model_dir / WEIGHTS, self.model_dir / REPORT
        if not (wpath.is_file() and rpath.is_file()):
            self.unavailable_reason = "Detector weights or report file is missing."
            return self.status
        report = json.loads(rpath.read_text(encoding="utf-8"))
        digest = hashlib.sha256(wpath.read_bytes()).hexdigest()
        if digest != report.get("weights_sha256"):
            self.unavailable_reason = "Detector weights do not match the evaluated model."
            return self.status
        try:
            model = build_model()
            model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
            model.eval()
        except Exception:  # noqa: BLE001
            self.unavailable_reason = "Detector failed to load."
            return self.status
        self.model, self.features, self.report = model, FeatureExtractor(), report
        self.version = f"{DETECTOR_NAME} sha256:{digest[:12]}"
        self.status, self.unavailable_reason = Status.AVAILABLE, ""
        return self.status

    def window_probs(self, x16: np.ndarray) -> tuple[list[float], list[tuple[float, float]]]:
        import torch
        wins, spans = crops(x16)
        with torch.no_grad():
            logits = self.model(self.features(torch.from_numpy(wins)))
        return [float(p) for p in torch.sigmoid(logits).numpy()], spans

    def classify(self, p: float) -> Authenticity:
        t = self.report["thresholds"]
        if p >= t["synthetic_at_or_above"]:
            return Authenticity.LIKELY_SYNTHETIC
        if p <= t["human_at_or_below"]:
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
                                  limitations=("Audio quality too low to judge the voice.",) + BASE_LIMITATIONS)
        x16 = audio.representations.get("acoustic")
        if x16 is None:
            raise ValueError("prepare_representations() must run first")
        t0 = time.perf_counter()
        probs, spans = self.window_probs(x16)
        latency = (time.perf_counter() - t0) * 1000
        p = float(np.mean(probs))
        cls = self.classify(p)
        limitations = list(BASE_LIMITATIONS)
        status = Status.AVAILABLE
        if q is QualityStatus.POOR:
            limitations.insert(0, "Poor audio quality: the voice result is reported as UNCERTAIN.")
            cls, status = Authenticity.UNCERTAIN, Status.DEGRADED
        evidence: tuple[EvidenceItem, ...] = ()
        if cls is Authenticity.LIKELY_SYNTHETIC:
            i = int(np.argmax(probs))
            evidence = (EvidenceItem(
                evidence_id="ac-1", source_component="acoustic", category="synthetic_speech_indicators",
                severity=Severity.MEDIUM,
                redacted_description="The voice sounds AI-generated to the trained detector.",
                timestamp_start=round(spans[i][0], 2),
                timestamp_end=round(min(spans[i][1], audio.metadata.duration_seconds), 2),
                supporting_context=f"AI-voice probability {p:.0%} (strongest window {probs[i]:.0%})",
                limitations=("An AI-generated voice alone does not mean fraud.",)),)
        return DetectorResult(DETECTOR_NAME, self.version, status, round(p, 4), SCORE_TYPE, cls,
                              ResultOrigin.LOCAL, segment_scores=tuple(round(s, 4) for s in probs),
                              evidence=evidence, quality=q, limitations=tuple(limitations),
                              latency_ms=round(latency, 1))
