"""Dataset D5: Gradium TTS clips from many catalog voices, for training the
AI-voice detector (owner approved up to 10,000 credits on 2026-12-20).

64 English catalog voices not used anywhere else in the project, split by
voice: 44 train / 10 val / 10 test. Each voice reads 4 short phone-style
sentences. Skips clips that already exist, so reruns cost nothing extra.

  .venv/Scripts/python.exe scripts/generate_detector_set.py --authorize
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio import decode_wav, encode_wav_pcm16, resample, to_mono  # noqa: E402
from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType, Status  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, GradiumService  # noqa: E402
from src.security import CreditBudget  # noqa: E402

BUDGET = 6_700  # second run: first run stopped at 153 clips (cap counts ~1.7x the real cost); real total stays < 10,000
N_VOICES = {"train": 44, "val": 10, "test": 10}
PER_VOICE = 4
OUT = ROOT / "data/processed/detector_synth"
RAW = ROOT / "data/raw/detector_synth"

SENTENCES = [
    "Hi, it's me, just calling to check in.", "Can you call me back when you get this?",
    "I'm running about ten minutes late today.", "The meeting moved to three o'clock.",
    "Did you see the message I sent earlier?", "Let me know if you need anything else.",
    "I'll pick up groceries on the way home.", "Your package should arrive tomorrow.",
    "Thanks for getting back to me so quickly.", "We still need to book the hotel.",
    "The weather looks great for the weekend.", "Can we move dinner to Friday instead?",
    "I left the keys on the kitchen table.", "Please remind me to call the dentist.",
    "This is a reminder about your appointment.", "Sorry I missed your call this morning.",
    "The train was delayed again, unfortunately.", "I think the store closes at nine.",
    "Could you send me the address again?", "We're almost there, see you soon.",
    "Hello, this is the front desk calling.", "Your order is ready for pickup now.",
    "I wanted to ask about the report.", "Have a good night, talk tomorrow.",
    "The kids have practice after school today.", "I found the document you were looking for.",
    "Is it okay if I bring a friend along?", "The car needs an oil change soon.",
    "I'll send the photos later tonight.", "Let's catch up properly next week.",
    "Hi, I'm calling about your recent order.", "Please stay on the line for a moment.",
    "We need to verify a few details first.", "Your account shows a recent payment.",
    "Can you confirm your date of birth?", "This call may be recorded for training.",
    "I need your help with something urgent.", "Don't worry, everything is fine here.",
    "The bank said they would call back.", "I just landed and I'm getting a taxi.",
    "My phone battery is almost dead.", "Can you transfer the money by Monday?",
    "We're having a small party on Saturday.", "The doctor said it's nothing serious.",
    "I'll be working from home tomorrow.", "Remember to lock the back door.",
    "The internet has been slow all day.", "I booked the tickets for next month.",
    "Mom asked if you're coming for lunch.", "Thanks again for all your help.",
    "Hey, quick question about the schedule.", "The delivery driver couldn't find the house.",
    "I'll text you the code when I'm there.", "Your subscription renews next week.",
    "We received your application, thank you.", "Please call this number back today.",
    "I'm outside, can you open the gate?", "The plumber is coming at noon.",
    "I'm sorry, I didn't catch your name.", "Let's meet at the usual coffee place.",
]


def pick_voices(voices: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    used = (ROOT / "scripts/generate_synthetic_set.py").read_text(encoding="utf-8")
    pool = sorted((v for v in voices if v["language"].lower().startswith("en") and v["uid"] not in used),
                  key=lambda v: v["uid"])
    rng = random.Random(20261220)
    rng.shuffle(pool)
    out, i = {}, 0
    for split, n in N_VOICES.items():
        out[split] = pool[i:i + n]
        i += n
    return out


async def main() -> int:
    load_dotenv(ROOT / ".env")
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, get_api_key(), CreditBudget(BUDGET))
    svc.authorize_live(LIVE_CONFIRMATION)
    splits = pick_voices(await svc.list_voices())
    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "detector_synth.csv"
    done = {r["clip_id"]: r for r in csv.DictReader(open(manifest, encoding="utf-8"))} if manifest.exists() else {}
    rng = random.Random(7)
    jobs = []
    for split, vs in splits.items():
        for v in vs:
            for k, text in enumerate(rng.sample(SENTENCES, PER_VOICE)):
                jobs.append((f"ds_{v['uid']}_{k}", split, v, text))
    rows: list[dict] = []
    sem = asyncio.Semaphore(4)

    async def one(clip_id: str, split: str, v: dict, text: str) -> None:
        if clip_id in done and (OUT / "wav" / f"{clip_id}.wav").exists():
            rows.append(done[clip_id])
            return
        async with sem:
            res = await svc.tts(text, v["uid"], source=SourceType.EVALUATION)
        if res.response.generation_status is not Status.AVAILABLE:
            print(f"{clip_id}: FAILED {res.response.error_code.value if res.response.error_code else '?'}")
            return
        (RAW / f"{clip_id}.wav").write_bytes(res.wav_bytes)
        x, h = decode_wav(res.wav_bytes, cfg.limits)
        wav16 = encode_wav_pcm16(resample(to_mono(x), h.sample_rate, 16_000), 16_000)
        (OUT / "wav" / f"{clip_id}.wav").write_bytes(wav16)
        rows.append({"clip_id": clip_id, "split": split, "label": "spoof", "engine": "gradium",
                     "voice_uid": v["uid"], "voice_name": v["name"], "text": text,
                     "duration_s": round(h.duration_s, 3), "request_id": res.response.request_id,
                     "credits_est": res.response.estimated_credits,
                     "wav16_sha256": hashlib.sha256(wav16).hexdigest()})

    await asyncio.gather(*(one(*j) for j in jobs))
    rows.sort(key=lambda r: r["clip_id"])
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"clips: {len(rows)} of {len(jobs)}; estimated credits this run: {svc.budget.spent:.0f}")
    print("provider balance:", await svc.credits())
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--authorize", action="store_true")
    if not p.parse_args().authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    sys.exit(asyncio.run(main()))
