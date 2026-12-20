"""Build the AI-voice detector dataset manifest (all audio 16 kHz mono WAV).

Human (label 0): every LibriSpeech test-clean utterance in the partial archive
  (8 speakers). Speakers 1320/260/5639 train, 7127 val, the 4 D1 test speakers test.
Synthetic (label 1):
  D2 Gradium set: dev voices train, test voices test.
  Kit clips (Gradium voice Owen, a D2 dev voice): train.
  D5 Gradium set (generate_detector_set.py): its own voice split.
  D6 Windows System.Speech voices: test only (an engine never seen in training).
The 8 demo scenario clips are never used for training or testing.

Usage: python -I scripts/prepare_detector_data.py
"""
from __future__ import annotations

import csv
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import io  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402  (dev-time FLAC decoding only)

from src.audio import encode_wav_pcm16  # noqa: E402

ARCHIVE = ROOT / "data/raw/librispeech_partial/test-clean.part.tar.gz"
HUMAN_DIR = ROOT / "data/processed/detector_human/wav"
FLAC = re.compile(r"^LibriSpeech/test-clean/(\d+)/(\d+)/(\1-\2-\d{4})\.flac$")
SPLIT = {"1320": "train", "260": "train", "5639": "train", "7127": "val",
         "2094": "test", "3575": "test", "6930": "test", "7729": "test"}
OUT = ROOT / "data/processed/detector_manifest.csv"


def human_rows() -> list[dict]:
    HUMAN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        with tarfile.open(ARCHIVE, mode="r|gz") as tar:
            for m in tar:
                fm = FLAC.match(m.name)
                if not (fm and m.isfile() and m.size < 8 * 1024 * 1024):
                    continue
                spk, uid = fm.group(1), fm.group(3)
                dst = HUMAN_DIR / f"{uid}.wav"
                if not dst.exists():
                    fh = tar.extractfile(m)
                    x, sr = sf.read(io.BytesIO(fh.read()), dtype="float32")
                    assert sr == 16000
                    dst.write_bytes(encode_wav_pcm16(np.asarray(x, dtype=np.float32), 16000))
                rows.append({"path": dst.relative_to(ROOT).as_posix(), "label": 0, "split": SPLIT[spk],
                             "group": f"spk{spk}", "engine": "human_librispeech"})
    except (EOFError, tarfile.ReadError):
        pass  # partial archive: truncated tail is expected
    return rows


def synth_rows() -> list[dict]:
    rows = []
    for r in csv.DictReader(open(ROOT / "data/processed/gradium_synth/gradium_synth.csv", encoding="utf-8")):
        rows.append({"path": f"data/processed/gradium_synth/wav/{r['clip_id']}.wav", "label": 1,
                     "split": "train" if r["split"] == "dev" else "test",
                     "group": f"gradium_{r['voice_name']}", "engine": "gradium"})
    for p in sorted((ROOT / "data/raw/kit_tts").glob("*_original.wav")):
        rows.append({"path": p.relative_to(ROOT).as_posix(), "label": 1, "split": "train",
                     "group": "gradium_Owen", "engine": "gradium"})
    d5 = ROOT / "data/processed/detector_synth/detector_synth.csv"
    if d5.exists():
        for r in csv.DictReader(open(d5, encoding="utf-8")):
            rows.append({"path": f"data/processed/detector_synth/wav/{r['clip_id']}.wav", "label": 1,
                         "split": r["split"], "group": f"gradium_{r['voice_uid']}", "engine": "gradium"})
    for p in sorted((ROOT / "data/processed/detector_sapi/wav").glob("*.wav")):
        rows.append({"path": p.relative_to(ROOT).as_posix(), "label": 1, "split": "test_unseen_engine",
                     "group": "sapi_" + p.stem.split("_")[1], "engine": "windows_sapi"})
    return rows


def main() -> int:
    rows = human_rows() + synth_rows()
    rows = [r for r in rows if (ROOT / r["path"]).exists()]
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "split", "group", "engine"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter((r["split"], r["label"]) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
