"""Automated end-to-end test set (owner approved up to 3,000 Gradium credits on 2026-12-20).

Builds data/evaluation/e2e/:
  source/gradium/<script_id>.wav  14 fictional test calls read by Gradium catalog voices
                                  that no other part of the project uses (12 English, 1 Spanish, 1 French)
  source/sapi/sapi_<id>.wav       the 12 English scripts read by Windows' built-in voices
                                  (made by scripts/make_sapi_e2e.ps1; a second, independent AI engine)
  source/human/<utt>.wav          8 genuine human clips: LibriSpeech test-clean (CC BY 4.0, openslr.org),
                                  2 per held-out speaker the detector never trained on
  blind/<opaque>.wav              every clip, renamed to a random id; the pipeline only ever sees these
  labels.csv                      ground truth, joined to predictions only after inference

Skips Gradium clips that already exist, so reruns cost nothing extra.

  .venv/Scripts/python.exe scripts/generate_e2e_set.py --authorize
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import random
import secrets
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio import decode_wav, encode_wav_pcm16, resample, to_mono  # noqa: E402
from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType, Status  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, GradiumService  # noqa: E402
from src.security import CreditBudget  # noqa: E402

E2E = ROOT / "data/evaluation/e2e"
BUDGET = 2_400           # estimate cap per run (1 credit/char; retries on RATE_LIMITED also reserve). Real task total stays < 3,000
HUMAN_SPEAKERS = ("2094", "3575", "6930", "7729")   # detector test split: never seen in training
DEMO_UTTS = {"1320-122612-0008", "260-123286-0016"}


def used_voice_ids() -> set[str]:
    text = (ROOT / "scripts/generate_synthetic_set.py").read_text(encoding="utf-8")
    text += (ROOT / "src/voice_defense.py").read_text(encoding="utf-8")
    man = ROOT / "data/processed/detector_synth/detector_synth.csv"
    ids = {r["voice_uid"] for r in csv.DictReader(open(man, encoding="utf-8"))}
    return ids | {w for w in text.replace('"', " ").replace("'", " ").split() if len(w) == 16}


def pick_voices(voices: list[dict[str, str]], scripts: list[dict]) -> dict[str, dict[str, str]]:
    used = used_voice_ids()
    rng = random.Random(20261221)
    out: dict[str, dict[str, str]] = {}
    for lang in sorted({s["language"] for s in scripts}):
        pool = sorted((v for v in voices if v["language"].lower().startswith(lang) and v["uid"] not in used),
                      key=lambda v: v["uid"])
        rng.shuffle(pool)
        for s, v in zip((s for s in scripts if s["language"] == lang), pool):
            out[s["id"]] = v
    return out


async def gradium_clips(scripts: list[dict]) -> list[dict]:
    load_dotenv(ROOT / ".env")
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, get_api_key(), CreditBudget(BUDGET))
    svc.authorize_live(LIVE_CONFIRMATION)
    before = await svc.credits()
    voices = pick_voices(await svc.list_voices(), scripts)
    out_dir = E2E / "source/gradium"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, sem = [], asyncio.Semaphore(1)

    async def one(s: dict) -> None:
        v = voices.get(s["id"])
        path = out_dir / f"{s['id']}.wav"
        row = {"script_id": s["id"], "voice_uid": v["uid"] if v else "", "voice_name": v["name"] if v else "",
               "voice_language": v["language"] if v else ""}
        if path.exists():
            rows.append(row)
            return
        if not v:
            print(f"{s['id']}: no unused catalog voice for language {s['language']}")
            return
        async with sem:
            res = await svc.tts(s["text"], v["uid"], source=SourceType.EVALUATION, allow_sensitive_eval_text=True)
        if res.response.generation_status is not Status.AVAILABLE:
            print(f"{s['id']}: FAILED {res.response.error_code.value if res.response.error_code else '?'}")
            return
        x, h = decode_wav(res.wav_bytes, cfg.limits)
        path.write_bytes(encode_wav_pcm16(resample(to_mono(x), h.sample_rate, 16_000), 16_000))
        rows.append(row | {"request_id": res.response.request_id})

    await asyncio.gather(*(one(s) for s in scripts))
    after = await svc.credits()
    spent = {k: round(before[k] - after.get(k, before[k]), 1) for k in before}
    print("credits before/after:", before, after)
    json.dump({"gradium_voices": sorted(rows, key=lambda r: r["script_id"]), "credits_before": before,
               "credits_after": after, "credits_spent": spent},
              open(E2E / "generation_log.json", "w", encoding="utf-8"), indent=2)
    return rows


def human_clips() -> list[dict]:
    src = ROOT / "data/processed/detector_human/wav"
    tr = {r["utt_id"]: r["transcript"] for r in csv.DictReader(open(
        ROOT / "data/processed/librispeech/librispeech_subset.csv", encoding="utf-8"))}
    out_dir = E2E / "source/human"
    out_dir.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    picked = []
    for spk in HUMAN_SPEAKERS:
        cands = []
        for p in sorted(src.glob(f"{spk}-*.wav")):
            if p.stem in DEMO_UTTS:
                continue
            d = sf.info(str(p)).duration
            if 4.0 <= d <= 10.0:
                cands.append((d, p))
        rng = random.Random(int(spk))
        for d, p in rng.sample(cands, 2):
            shutil.copyfile(p, out_dir / p.name)
            picked.append({"utt": p.stem, "duration_s": round(d, 2), "transcript": tr.get(p.stem, "")})
    return picked


def build_blind(scripts: list[dict], humans: list[dict]) -> None:
    by_id = {s["id"]: s for s in scripts}
    blind = E2E / "blind"
    if blind.exists():
        shutil.rmtree(blind)
    blind.mkdir()
    rows = []
    for p in sorted((E2E / "source/gradium").glob("*.wav")):
        s = by_id[p.stem]
        rows.append((p, {"voice_label": "ai", "engine": "gradium", "script_id": s["id"],
                         "content_label": s["content_label"], "language": s["language"], "reference_text": s["text"],
                         "key_phrases": "|".join(s["key_phrases"])}))
    for p in sorted((E2E / "source/sapi").glob("sapi_*.wav")):
        s = by_id[p.stem.removeprefix("sapi_")]
        rows.append((p, {"voice_label": "ai", "engine": "windows_sapi", "script_id": s["id"],
                         "content_label": s["content_label"], "language": s["language"], "reference_text": s["text"],
                         "key_phrases": "|".join(s["key_phrases"])}))
    for h in humans:
        rows.append((E2E / "source/human" / f"{h['utt']}.wav",
                     {"voice_label": "human", "engine": "human_librispeech", "script_id": h["utt"],
                      "content_label": "benign_narrative", "language": "en", "reference_text": h["transcript"],
                      "key_phrases": ""}))
    rng = random.Random(secrets.randbits(64))
    rng.shuffle(rows)
    labels = []
    for p, lab in rows:
        cid = secrets.token_hex(6)
        data = p.read_bytes()
        (blind / f"{cid}.wav").write_bytes(data)
        labels.append({"clip_id": cid, **lab, "sha256": hashlib.sha256(data).hexdigest()})
    with open(E2E / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)
    print(f"blind clips: {len(labels)}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--authorize", action="store_true")
    args = p.parse_args()
    scripts = json.load(open(E2E / "scripts.json", encoding="utf-8"))["scripts"]
    if not args.authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    asyncio.run(gradium_clips(scripts))
    humans = human_clips()
    build_blind(scripts, humans)
    return 0


if __name__ == "__main__":
    sys.exit(main())
