"""Preliminary acoustic evaluation of AASIST-L on D1 (LibriSpeech, bona fide)
vs D2 (Gradium TTS, spoof), split by speaker / voice.

Pre-registered rules (written before any score was seen, 2026-12-19):
  * thresholds are fitted on the dev split only;
  * the detector counts as usable only if dev ROC-AUC >= 0.70;
  * uncertain band = dev EER threshold +/- 25 % of |median_bona - median_spoof| (dev);
  * the test split is scored once with those frozen thresholds.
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

from src.acoustic import DETECTOR_NAME, WEIGHTS_SHA256, AcousticDetector  # noqa: E402
from src.audio import load_audio_file, prepare_representations  # noqa: E402
from src.config import Config  # noqa: E402
from src.contracts import SourceType, Status  # noqa: E402
from src.evaluation import binary_report, bootstrap_ci, eer, roc_auc  # noqa: E402

AUC_MIN = 0.70
BAND = 0.25


def load_set(csv_path: Path, wav_dir: Path, id_col: str, label: str, sha_col: str) -> list[dict]:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    for r in rows:
        data = (wav_dir / f"{r[id_col]}.wav").read_bytes()
        if hashlib.sha256(data).hexdigest() != r[sha_col]:
            raise SystemExit(f"hash mismatch for {r[id_col]}")
        r.update(clip_id=r[id_col], label=label, sha=r[sha_col], wav_dir=str(wav_dir))
    return rows


def main() -> int:
    torch.set_num_threads(4)
    cfg = Config(project_root=ROOT)
    det = AcousticDetector(cfg, thresholds_path=ROOT / "models" / "__none__.json")  # never use old thresholds
    assert det.load() is Status.AVAILABLE, det.unavailable_reason
    bona = load_set(ROOT / "data/processed/librispeech/librispeech_subset.csv",
                    ROOT / "data/processed/librispeech/wav", "utt_id", "bonafide", "wav_sha256")
    spoof = load_set(ROOT / "data/processed/gradium_synth/gradium_synth.csv",
                     ROOT / "data/processed/gradium_synth/wav", "clip_id", "spoof", "wav16_sha256")
    clips = bona + spoof
    shas = [c["sha"] for c in clips]
    assert len(set(shas)) == len(shas), "duplicate audio across sets"
    dev_spk = {c["speaker"] for c in bona if c["split"] == "dev"}
    test_spk = {c["speaker"] for c in bona if c["split"] == "test"}
    dev_voice = {c["voice_uid"] for c in spoof if c["split"] == "dev"}
    test_voice = {c["voice_uid"] for c in spoof if c["split"] == "test"}
    assert not dev_spk & test_spk and not dev_voice & test_voice, "split leakage"

    per_clip = []
    t_all = time.perf_counter()
    n_windows = 0
    for c in clips:
        audio = load_audio_file(Path(c["wav_dir"]), f"{c['clip_id']}.wav", SourceType.EVALUATION, cfg)
        prepare_representations(audio, cfg)
        t0 = time.perf_counter()
        seg, _ = det.score_windows(audio.representations["acoustic"])
        ms = (time.perf_counter() - t0) * 1000
        n_windows += len(seg)
        per_clip.append({"clip_id": c["clip_id"], "split": c["split"], "label": c["label"],
                         "group": c.get("speaker") or c.get("voice_name"),
                         "duration_s": audio.metadata.duration_seconds, "quality": audio.metadata.quality_status.value,
                         "windows": len(seg), "score": float(np.median(seg)), "latency_ms": round(ms, 1)})
    total_s = time.perf_counter() - t_all

    def scores(split: str, label: str) -> np.ndarray:
        return np.array([p["score"] for p in per_clip if p["split"] == split and p["label"] == label])

    db, ds = scores("dev", "bonafide"), scores("dev", "spoof")
    dev_auc = roc_auc(db, ds)
    dev_eer, t_eer = eer(db, ds)
    margin = BAND * abs(float(np.median(db)) - float(np.median(ds)))
    usable = dev_auc >= AUC_MIN
    thresholds = {"detector": DETECTOR_NAME, "weights_sha256": WEIGHTS_SHA256, "fitted_on": "dev split only",
                  "usable": usable, "dev_auc": round(dev_auc, 4), "dev_eer": round(dev_eer, 4),
                  "eer_threshold": round(t_eer, 4), "spoof_below": round(t_eer - margin, 4),
                  "bonafide_above": round(t_eer + margin, 4), "rule": __doc__.strip().splitlines()[-4:]}

    tb, ts = scores("test", "bonafide"), scores("test", "spoof")
    test_auc = roc_auc(tb, ts)
    auc_ci = bootstrap_ci(roc_auc, tb, ts)
    oracle_eer, _ = eer(tb, ts)
    # binary at the frozen dev EER threshold; positive class = synthetic (what a user cares about)
    test_rows = [p for p in per_clip if p["split"] == "test"]
    y_true = [1 if p["label"] == "spoof" else 0 for p in test_rows]
    y_pred = [1 if p["score"] < t_eer else 0 for p in test_rows]
    binary = binary_report(y_true, y_pred)
    det.thresholds = thresholds
    three_way = {}
    for p in test_rows:
        cls = det.classify(p["score"]).value
        three_way.setdefault(p["label"], {}).setdefault(cls, 0)
        three_way[p["label"]][cls] += 1

    result = {
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "detector": det.version,
        "torch": torch.__version__, "device": "cpu", "threads": torch.get_num_threads(),
        "counts": {"dev_bonafide": len(db), "dev_spoof": len(ds), "test_bonafide": len(tb), "test_spoof": len(ts)},
        "dev": {"auc": dev_auc, "eer": dev_eer, "eer_threshold": t_eer,
                "median_bonafide": float(np.median(db)), "median_spoof": float(np.median(ds))},
        "thresholds": thresholds,
        "test": {"auc": test_auc, "auc_95ci_bootstrap": auc_ci, "oracle_eer_diagnostic": oracle_eer,
                 "median_bonafide": float(np.median(tb)), "median_spoof": float(np.median(ts)),
                 "binary_at_dev_threshold_positive_is_synthetic": binary, "three_way_at_dev_band": three_way},
        "latency": {"clips": len(per_clip), "windows": n_windows, "total_s": round(total_s, 2),
                    "mean_ms_per_window": round(1000 * total_s / n_windows, 1)},
    }
    out = ROOT / "artifacts/evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "acoustic_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "acoustic_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_clip[0]))
        w.writeheader()
        w.writerows(per_clip)
    (ROOT / "models/acoustic_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("counts", "dev", "test", "latency")}, indent=2))
    print("thresholds usable:", usable)
    return 0


if __name__ == "__main__":
    sys.exit(main())
