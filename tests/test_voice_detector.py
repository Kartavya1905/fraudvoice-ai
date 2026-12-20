"""Trained AI-voice detector and the plain-language result card."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.config import Config
from src.contracts import Authenticity, Mode, SourceType, Status
from src.gradium_client import GradiumService
from src.pipeline import FraudVoicePipeline
from src.report_view import render_report
from src.voice_detector import REPORT, WEIGHTS, VoiceDetector, crops

ROOT = Path(__file__).resolve().parent.parent
pytest.importorskip("torch")


def detector() -> VoiceDetector:
    d = VoiceDetector(Config(project_root=ROOT))
    assert d.load() is Status.AVAILABLE
    return d


def test_crops_cover_clip_and_tile_short_audio():
    w, spans = crops(np.ones(16000 * 5, dtype=np.float32))
    assert w.shape == (4, 32000) and spans[0] == (0.0, 2.0) and spans[-1] == (3.0, 5.0)
    w, spans = crops(np.ones(8000, dtype=np.float32))
    assert w.shape == (1, 32000) and spans == [(0.0, 0.5)]


def test_weights_must_match_report(tmp_path):
    (tmp_path / "models").mkdir()
    shutil.copy(ROOT / "models" / REPORT, tmp_path / "models" / REPORT)
    (tmp_path / "models" / WEIGHTS).write_bytes(b"not the evaluated weights")
    d = VoiceDetector(Config(project_root=tmp_path))
    assert d.load() is Status.UNAVAILABLE and "do not match" in d.unavailable_reason


def test_missing_files_mean_unavailable_not_guess(tmp_path):
    d = VoiceDetector(Config(project_root=tmp_path))
    assert d.load() is Status.UNAVAILABLE


def test_thresholds_are_the_fixed_ones():
    rep = json.loads((ROOT / "models" / REPORT).read_text(encoding="utf-8"))
    assert rep["thresholds"] == {"human_at_or_below": 0.35, "synthetic_at_or_above": 0.65}
    d = detector()
    assert d.classify(0.9) is Authenticity.LIKELY_SYNTHETIC
    assert d.classify(0.1) is Authenticity.LIKELY_BONAFIDE
    assert d.classify(0.5) is Authenticity.UNCERTAIN


def run(sid: str, det: VoiceDetector):
    cfg = Config(mode=Mode.OFFLINE, project_root=ROOT)
    pipe = FraudVoicePipeline(cfg, det, GradiumService(cfg, None))
    wav = (ROOT / f"artifacts/approved_demo_audio/scenario_{sid}.wav").read_bytes()
    return asyncio.run(pipe.analyze(wav, source=SourceType.DEMO_CACHED, scenario_id=sid))


def test_demo_scam_call_flagged_ai_voice_and_human_clip_not():
    det = detector()
    r4, r1 = run("s4", det), run("s1", det)
    assert r4.acoustic.classification is Authenticity.LIKELY_SYNTHETIC and r4.acoustic.score > 0.65
    assert r1.acoustic.classification is Authenticity.LIKELY_BONAFIDE and r1.acoustic.score < 0.35
    assert r4.assessment.caution_level.value == "HIGH_RISK"


def test_poor_audio_is_reported_uncertain():
    r5 = run("s5", detector())
    assert r5.acoustic.classification is Authenticity.UNCERTAIN and r5.acoustic.status is Status.DEGRADED


def test_report_card_is_plain_and_labels_origins():
    html = render_report(run("s4", detector()), title="t")
    for text in ("Likely a scam", "What the caller asked for", "Is the voice AI-generated?", "Sounds AI-generated",
                 "Asks for a code or password", "(CACHED)", "(LOCAL)", "Recording quality"):
        assert text in html
    assert "<script" not in html


def test_report_card_without_transcript_says_words_not_checked():
    det = detector()
    cfg = Config(mode=Mode.OFFLINE, project_root=ROOT)
    pipe = FraudVoicePipeline(cfg, det, GradiumService(cfg, None))
    wav = (ROOT / "artifacts/approved_demo_audio/scenario_s1.wav").read_bytes()
    r = asyncio.run(pipe.analyze(wav, source=SourceType.CUSTOM, speak=False))
    html = render_report(r, title="Your recording")
    assert "Words not checked" in html and "Sounds like a real person" in html
