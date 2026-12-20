"""Generate dataset D2: Gradium TTS reading the same sentences as the
LibriSpeech subset (paired design), with voices disjoint between dev and test.

Uses real credits (~6k). Run:
  .venv/Scripts/python.exe scripts/generate_synthetic_set.py --authorize
Skips clips that already exist, so reruns cost nothing extra.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio import decode_wav, encode_wav_pcm16, resample, to_mono  # noqa: E402
from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType, Status  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, GradiumService  # noqa: E402
from src.security import CreditBudget  # noqa: E402

VOICES = {  # chosen 2026-12-19 from the public catalog: ordinary voices, 2 male + 2 female per split
    "dev": [("3ZFJotntJMBwFIHQ", "Owen", "Male"), ("4E45q0XDPBKgotfA", "Laurel", "Female"),
            ("6MFfc37kq0sBjBjy", "Sterling", "Male"), ("So1JQqkLvBzUhTIP", "Lydia", "Female")],
    "test": [("Tlp11Ya34Q22gf67", "Nora", "Female"), ("xFGFwDSb5qLK7wGh", "Elliot", "Male"),
             ("MsHBgVs7A2gIyIaY", "Tamsin", "Female"), ("kfzLbcdE_yXgLeUI", "Archie", "Male")],
}
SRC_CSV = ROOT / "data/processed/librispeech/librispeech_subset.csv"
OUT = ROOT / "data/processed/gradium_synth"
RAW = ROOT / "data/raw/gradium_synth"


def sentence_case(upper: str) -> str:
    """LibriSpeech transcripts are upper case without punctuation; read them as prose."""
    words = upper.lower().split()
    words = ["I" if w == "i" else ("I" + w[1:] if w.startswith("i'") else w) for w in words]
    s = " ".join(words)
    return s[:1].upper() + s[1:] + "."


async def main() -> int:
    load_dotenv(ROOT / ".env")
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, get_api_key(), CreditBudget(8_000))
    svc.authorize_live(LIVE_CONFIRMATION)
    rows = list(csv.DictReader(open(SRC_CSV, encoding="utf-8")))
    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "gradium_synth.csv"
    done = {r["clip_id"]: r for r in csv.DictReader(open(manifest_path, encoding="utf-8"))} if manifest_path.exists() else {}
    out_rows = []
    counters = {"dev": 0, "test": 0}
    for r in rows:
        split = r["split"]
        uid, vname, gender = VOICES[split][counters[split] % 4]
        counters[split] += 1
        clip_id = f"gs_{r['utt_id']}"
        if clip_id in done and (OUT / "wav" / f"{clip_id}.wav").exists():
            out_rows.append(done[clip_id])
            continue
        text = sentence_case(r["transcript"])
        res = await svc.tts(text, uid, source=SourceType.EVALUATION)
        if res.response.generation_status is not Status.AVAILABLE:
            print(f"{clip_id}: FAILED {res.response.error_code.value}")
            continue
        (RAW / f"{clip_id}.wav").write_bytes(res.wav_bytes)
        x, h = decode_wav(res.wav_bytes, cfg.limits)
        wav16 = encode_wav_pcm16(resample(to_mono(x), h.sample_rate, 16_000), 16_000)
        (OUT / "wav" / f"{clip_id}.wav").write_bytes(wav16)
        out_rows.append({"clip_id": clip_id, "paired_utt": r["utt_id"], "split": split, "label": "spoof",
                         "voice_uid": uid, "voice_name": vname, "voice_gender": gender, "text": text,
                         "duration_s": round(h.duration_s, 3), "request_id": res.response.request_id,
                         "latency_ms": res.response.latency_ms, "credits_est": res.response.estimated_credits,
                         "raw_sha256": hashlib.sha256(res.wav_bytes).hexdigest(),
                         "wav16_sha256": hashlib.sha256(wav16).hexdigest()})
        print(f"{clip_id} {split} {vname}: {h.duration_s:.2f}s {res.response.latency_ms}ms")
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"clips: {len(out_rows)}; estimated credits this run: {svc.budget.spent}")
    print("provider balance:", await svc.credits())
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--authorize", action="store_true")
    if not p.parse_args().authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    sys.exit(asyncio.run(main()))
