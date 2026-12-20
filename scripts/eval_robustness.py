"""M6 local robustness (no Gradium credits): how audio degradation changes the
quality gate and the acoustic detector on the TEST split (20 human + 20 Gradium).

Conditions: clean, white noise at 20/10/0 dB SNR, telephone (8 kHz + mu-law), short (first 2 s).
Outputs aggregate numbers only: artifacts/evaluation/robustness_eval.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.acoustic import AcousticDetector  # noqa: E402
from src.audio import encode_wav_pcm16, load_audio_bytes, prepare_representations, resample  # noqa: E402
from src.config import Config  # noqa: E402
from src.contracts import SourceType  # noqa: E402
from src.evaluation import roc_auc  # noqa: E402


def noise(x, snr_db, rng):
    rms = float(np.sqrt(np.mean(x ** 2)))
    return np.clip(x + rng.standard_normal(len(x)).astype(np.float32) * rms / 10 ** (snr_db / 20), -1, 1)


def telephone(x):
    y = resample(x, 16_000, 8_000)
    mu = 255.0
    q = np.round((np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu) + 1) / 2 * 255) / 255 * 2 - 1
    y = np.sign(q) * (np.expm1(np.abs(q) * np.log1p(mu)) / mu)
    return resample(y.astype(np.float32), 8_000, 16_000)


CONDITIONS = {
    "clean": lambda x, r: x, "noise_20db": lambda x, r: noise(x, 20, r), "noise_10db": lambda x, r: noise(x, 10, r),
    "noise_0db": lambda x, r: noise(x, 0, r), "telephone_mulaw": lambda x, r: telephone(x),
    "short_2s": lambda x, r: x[:32_000],
}


def main() -> int:
    cfg = Config(project_root=ROOT)
    det = AcousticDetector(cfg)
    det.load()
    clips = []
    for r in csv.DictReader(open(ROOT / "data/processed/librispeech/librispeech_subset.csv", encoding="utf-8")):
        if r["split"] == "test":
            clips.append((0, ROOT / "data/processed/librispeech/wav" / f"{r['utt_id']}.wav"))
    for r in csv.DictReader(open(ROOT / "data/processed/gradium_synth/gradium_synth.csv", encoding="utf-8")):
        if r["split"] == "test":
            clips.append((1, ROOT / "data/processed/gradium_synth/wav" / f"{r['clip_id']}.wav"))
    out = {}
    for name, fn in CONDITIONS.items():
        rng = np.random.default_rng(42)
        y, s, quality, auth = [], [], Counter(), Counter()
        for label, path in clips:
            base = load_audio_bytes(path.read_bytes(), SourceType.EVALUATION, cfg)
            x = fn(base.samples.astype(np.float32), rng)
            a = prepare_representations(load_audio_bytes(encode_wav_pcm16(x, 16_000), SourceType.EVALUATION, cfg), cfg)
            res = det.analyze(a)
            quality[a.metadata.quality_status.value] += 1
            auth[res.classification.value] += 1
            if res.score is not None:
                y.append(label); s.append(res.score)
        # same convention as eval_acoustic: human (bona fide) is positive, higher logit => more human
        hum = [v for v, l in zip(s, y) if l == 0]; gen = [v for v, l in zip(s, y) if l == 1]
        auc = roc_auc(hum, gen) if hum and gen else None
        out[name] = {"n": len(clips), "scored": len(s), "quality": dict(quality), "authenticity": dict(auth),
                     "auc_bonafide_positive": None if auc is None else round(auc, 4),
                     "mean_score_human": round(float(np.mean([v for v, l in zip(s, y) if l == 0])), 4) if s else None,
                     "mean_score_gradium": round(float(np.mean([v for v, l in zip(s, y) if l == 1])), 4) if s else None}
        print(name, out[name])
    (ROOT / "artifacts/evaluation/robustness_eval.json").write_text(json.dumps(
        {"split": "test", "note": "Aggregates only. AUC: human positive, same as acoustic_eval.json; 0.5 = chance.", "conditions": out}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
