"""Train and evaluate the FraudVoice AI-voice detector (src/voice_detector.py).

Data: data/processed/detector_manifest.csv (scripts/prepare_detector_data.py).
Splits are by speaker / by voice, so no test speaker or test voice is ever
seen in training. The 2 LibriSpeech utterances used in the demo are dropped.
Thresholds are fixed before testing (0.35 / 0.65) and the test sets are
scored once with the model chosen on the validation split.

Augmentation (applied to human and AI clips alike, so channel effects are not
a shortcut): gain, background noise, low-pass / telephone band, 8-bit mu-law,
room reverb.

Usage: python -I scripts/train_voice_detector.py
Writes models/voice_detector.pt and models/voice_detector_report.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.audio import decode_wav, resample, to_mono  # noqa: E402
from src.config import Config  # noqa: E402
from src.voice_detector import (CROP_S, REPORT, SR, WEIGHTS, FeatureExtractor, build_model,  # noqa: E402
                                crops)

SEED = 1220
EPOCHS = 30
CROPS_PER_EPOCH = 768
BATCH = 32
THRESHOLDS = {"human_at_or_below": 0.35, "synthetic_at_or_above": 0.65}
DEMO_UTTS = {"1320-122612-0008", "260-123286-0016"}


def load(path: Path, cfg: Config) -> np.ndarray:
    x, h = decode_wav(path.read_bytes(), cfg.limits)
    x = to_mono(x)
    if h.sample_rate != SR:
        x = resample(x, h.sample_rate, SR)
    x = x.astype(np.float32)
    peak = float(np.max(np.abs(x))) or 1.0
    return x / peak * 0.9


# ---------------------------------------------------------------- augmentation
def lowpass(x: np.ndarray, cutoff: float, lo: float = 0.0) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X[(f > cutoff) | (f < lo)] = 0
    return np.fft.irfft(X, n=len(x)).astype(np.float32)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = x * rng.uniform(0.2, 1.0)
    if rng.random() < 0.3:  # room reverb
        n = int(rng.uniform(0.1, 0.4) * SR)
        ir = rng.standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / (n / 6.0)).astype(np.float32)
        ir[0] = 1.0
        y = np.convolve(x, ir * rng.uniform(0.05, 0.3))[:len(x)]
        x = (y / (np.max(np.abs(y)) + 1e-9) * np.max(np.abs(x))).astype(np.float32)
    if rng.random() < 0.4:  # telephone band or other low-pass
        x = lowpass(x, 3400, 300) if rng.random() < 0.5 else lowpass(x, rng.uniform(4000, 7500))
    if rng.random() < 0.5:  # background noise
        snr = rng.uniform(5, 35)
        noise = rng.standard_normal(len(x)).astype(np.float32)
        if rng.random() < 0.5:
            noise = np.cumsum(noise) * 0.02  # brownish
            noise -= noise.mean()
        p = float(np.mean(x ** 2)) + 1e-9
        x = x + noise * np.sqrt(p / (10 ** (snr / 10)) / (float(np.mean(noise ** 2)) + 1e-9))
    if rng.random() < 0.2:  # 8-bit mu-law codec
        mu = 255.0
        c = np.clip(x, -1, 1)
        y = np.sign(c) * np.log1p(mu * np.abs(c)) / np.log1p(mu)
        y = np.round(y * 127) / 127
        x = np.sign(y) * (np.power(1 + mu, np.abs(y)) - 1) / mu
    return np.clip(x, -1, 1).astype(np.float32)


def random_crop(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = int(CROP_S * SR)
    if len(x) <= n:
        return np.tile(x, int(np.ceil(n / len(x))))[:n]
    s = int(rng.integers(0, len(x) - n))
    return x[s:s + n]


# ---------------------------------------------------------------- metrics
def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    best = 1.0
    for t in np.unique(scores):
        fpr = float(np.mean(scores[labels == 0] >= t))
        fnr = float(np.mean(scores[labels == 1] < t))
        best = min(best, max(fpr, fnr))
    return best


def three_way(p: np.ndarray, labels: np.ndarray) -> dict:
    syn = p >= THRESHOLDS["synthetic_at_or_above"]
    hum = p <= THRESHOLDS["human_at_or_below"]
    unc = ~(syn | hum)
    out = {"n": int(len(p)), "uncertain_rate": round(float(unc.mean()), 3)}
    for name, lab in (("human", 0), ("ai", 1)):
        m = labels == lab
        if m.any():
            correct = syn[m] if lab == 1 else hum[m]
            wrong = hum[m] if lab == 1 else syn[m]
            out[name] = {"n": int(m.sum()), "correct": round(float(correct.mean()), 3),
                         "wrong": round(float(wrong.mean()), 3), "uncertain": round(float(unc[m].mean()), 3)}
    return out


def score_clips(model, feats, waves: list[np.ndarray]) -> np.ndarray:
    out = []
    with torch.no_grad():
        for x in waves:
            w, _ = crops(x)
            out.append(float(torch.sigmoid(model(feats(torch.from_numpy(w)))).mean()))
    return np.array(out)


def summary(p: np.ndarray, labels: np.ndarray) -> dict:
    d = three_way(p, labels)
    if len(set(labels.tolist())) == 2:
        d["auc"] = round(auc(p, labels), 4)
        d["eer"] = round(eer(p, labels), 4)
    d["accuracy_at_0.5"] = round(float(np.mean((p >= 0.5) == (labels == 1))), 4)
    return d


def main() -> int:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cfg = Config(project_root=ROOT)
    rows = [r for r in csv.DictReader(open(ROOT / "data/processed/detector_manifest.csv", encoding="utf-8"))
            if Path(r["path"]).stem not in DEMO_UTTS]
    waves = {r["path"]: load(ROOT / r["path"], cfg) for r in rows}
    by_split: dict[str, list[dict]] = {}
    for r in rows:
        by_split.setdefault(r["split"], []).append(r)
    train = by_split["train"]
    pools = {lab: [waves[r["path"]] for r in train if int(r["label"]) == lab] for lab in (0, 1)}
    print({k: len(v) for k, v in by_split.items()}, {k: len(v) for k, v in pools.items()})

    feats = FeatureExtractor()
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = torch.nn.BCEWithLogitsLoss()
    val = by_split["val"]
    val_w = [waves[r["path"]] for r in val]
    val_y = np.array([int(r["label"]) for r in val])
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        labels = rng.integers(0, 2, CROPS_PER_EPOCH)
        total = 0.0
        for i in range(0, CROPS_PER_EPOCH, BATCH):
            ys = labels[i:i + BATCH]
            xs = np.stack([augment(random_crop(pools[y][rng.integers(len(pools[y]))], rng), rng) for y in ys])
            logits = model(feats(torch.from_numpy(xs)))
            loss = lossf(logits, torch.from_numpy(ys.astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(ys)
        sched.step()
        model.eval()
        pv = score_clips(model, feats, val_w)
        a = auc(pv, val_y)
        bce = float(np.mean(-(val_y * np.log(pv + 1e-6) + (1 - val_y) * np.log(1 - pv + 1e-6))))
        sel = a - 0.1 * bce
        history.append({"epoch": ep + 1, "train_loss": round(total / CROPS_PER_EPOCH, 4),
                        "val_auc": round(a, 4), "val_bce": round(bce, 4)})
        print(history[-1], f"{time.time() - t0:.0f}s", flush=True)
        if sel > best:
            best, best_state = sel, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    wpath = ROOT / "models" / WEIGHTS
    torch.save(best_state, wpath)

    # ---------------------------------------------------------------- evaluation (once)
    results = {}
    for split in ("val", "test", "test_unseen_engine"):
        rs = by_split.get(split, [])
        p = score_clips(model, feats, [waves[r["path"]] for r in rs])
        y = np.array([int(r["label"]) for r in rs])
        results[split] = summary(p, y)
        if split == "test":
            for eng in sorted({r["engine"] for r in rs}):
                m = np.array([r["engine"] == eng for r in rs])
                results[f"test[{eng}]"] = three_way(p[m], y[m])
    test = by_split["test"]
    y = np.array([int(r["label"]) for r in test])
    eval_rng = np.random.default_rng(99)
    degr = {
        "noise_15dB": lambda x: x + eval_rng.standard_normal(len(x)).astype(np.float32)
        * np.sqrt(np.mean(x ** 2) / 10 ** 1.5),
        "telephone_band": lambda x: lowpass(x, 3400, 300),
    }
    for name, fn in degr.items():
        p = score_clips(model, feats, [np.clip(fn(waves[r["path"]]), -1, 1).astype(np.float32) for r in test])
        results[f"test+{name}"] = summary(p, y)
    demo = {}
    for p in sorted((ROOT / "artifacts/approved_demo_audio").glob("scenario_s*.wav")):
        demo[p.stem] = round(float(score_clips(model, feats, [load(p, cfg)])[0]), 4)
    report = {
        "detector": "FraudVoice-CNN",
        "weights_sha256": hashlib.sha256(wpath.read_bytes()).hexdigest(),
        "trained": time.strftime("%Y-%m-%d"),
        "params": int(sum(p.numel() for p in model.parameters())),
        "thresholds": THRESHOLDS,
        "threshold_rule": "fixed before testing; not tuned on any test split",
        "data": {k: {"clips": len(v), "human": sum(int(r["label"]) == 0 for r in v),
                     "ai": sum(int(r["label"]) == 1 for r in v),
                     "groups": len({r["group"] for r in v})} for k, v in by_split.items()},
        "training": {"epochs": EPOCHS, "crops_per_epoch": CROPS_PER_EPOCH, "seed": SEED,
                     "selected_by": "val AUC - 0.1 x val BCE", "history": history,
                     "seconds": round(time.time() - t0)},
        "results": results,
        "demo_scenarios_probability_ai": demo,
    }
    (ROOT / "models" / REPORT).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("data", "results", "demo_scenarios_probability_ai")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
