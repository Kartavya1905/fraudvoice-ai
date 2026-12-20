import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.acoustic import DETECTOR_NAME, WEIGHTS_SHA256, AcousticDetector
from src.audio import load_audio_bytes, prepare_representations
from src.config import Config
from src.contracts import Authenticity, QualityStatus, SourceType, Status
from tests.conftest import ROOT, speechlike, wav_bytes

WEIGHTS = ROOT / "models" / "AASIST-L.pth"
needs_model = pytest.mark.skipif(not WEIGHTS.is_file(), reason="weights not present")


def _audio(cfg, x=None):
    a = load_audio_bytes(wav_bytes(speechlike(5.0) if x is None else x), SourceType.EVALUATION, cfg)
    return prepare_representations(a, cfg)


def test_missing_weights_unavailable(tmp_path):
    det = AcousticDetector(Config(project_root=tmp_path))
    assert det.load() is Status.UNAVAILABLE
    r = det.analyze(_audio(Config()))
    assert r.status is Status.UNAVAILABLE and r.score is None and r.classification is Authenticity.UNAVAILABLE
    assert "missing" in r.limitations[0]


def test_tampered_weights_rejected(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "AASIST-L.pth").write_bytes(b"PK\x03\x04 not the real file")
    det = AcousticDetector(Config(project_root=tmp_path))
    assert det.load() is Status.UNAVAILABLE and "hash" in det.unavailable_reason


@needs_model
def test_real_inference_is_finite_and_deterministic():
    cfg = Config(project_root=ROOT)
    det = AcousticDetector(cfg, thresholds_path=ROOT / "models" / "__none__.json")
    assert det.load() is Status.AVAILABLE
    a = _audio(cfg)
    r1, r2 = det.analyze(a), det.analyze(a)
    assert r1.score is not None and np.isfinite(r1.score) and r1.score == r2.score
    assert len(r1.segment_scores) == 2  # 5 s -> two 4.04 s windows (start + tail)
    # no thresholds -> never claims an authenticity class
    assert r1.classification is Authenticity.UNCERTAIN and r1.status is Status.DEGRADED


@needs_model
def test_thresholds_and_quality_gates(tmp_path):
    cfg = Config(project_root=ROOT)
    tpath = tmp_path / "t.json"
    tpath.write_text(json.dumps({"detector": DETECTOR_NAME, "weights_sha256": WEIGHTS_SHA256, "usable": True,
                                 "spoof_below": -1.0, "bonafide_above": 1.0}))
    det = AcousticDetector(cfg, thresholds_path=tpath)
    det.load()
    assert det.classify(-2.0) is Authenticity.LIKELY_SYNTHETIC
    assert det.classify(0.0) is Authenticity.UNCERTAIN
    assert det.classify(2.0) is Authenticity.LIKELY_BONAFIDE
    silent = _audio(cfg, np.zeros(48_000, dtype=np.float32))
    r = det.analyze(silent)
    assert r.status is Status.INSUFFICIENT_EVIDENCE and r.score is None
    noisy = _audio(cfg, np.clip(speechlike(5.0, level=1.0) * 4, -1, 1))
    assert noisy.metadata.quality_status is QualityStatus.POOR
    r = det.analyze(noisy)
    assert r.classification is Authenticity.UNCERTAIN and r.status is Status.DEGRADED


@needs_model
def test_unusable_thresholds_are_ignored(tmp_path):
    cfg = Config(project_root=ROOT)
    tpath = tmp_path / "t.json"
    tpath.write_text(json.dumps({"detector": DETECTOR_NAME, "weights_sha256": WEIGHTS_SHA256, "usable": False,
                                 "spoof_below": -1.0, "bonafide_above": 1.0}))
    det = AcousticDetector(cfg, thresholds_path=tpath)
    det.load()
    assert det.classify(-5.0) is Authenticity.UNCERTAIN
