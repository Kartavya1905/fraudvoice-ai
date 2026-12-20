"""Generate the demo-video narration with a Gradium stock voice, then check it with Gradium STT.

The owner asked (2026-12-20) for narration by Gradium TTS stock voices. Cost: 1 credit per character
for TTS (~1,850) plus 2 credits per second for the STT check (~270). Hard cap: CreditBudget(2_600).
Segments that already have a WAV are skipped, so reruns cost nothing extra.

  .venv/Scripts/python.exe video/make_narration.py --authorize
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio import decode_wav, encode_wav_pcm16, float_to_pcm16, resample, to_mono  # noqa: E402
from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType, Status  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, GradiumService  # noqa: E402
from src.security import CreditBudget  # noqa: E402
from src.text_metrics import word_error_rate  # noqa: E402

BUDGET = 2_600
VIDEO = ROOT / "video"
OUT = VIDEO / "narration"


async def main() -> int:
    spec = json.loads((VIDEO / "narration.json").read_text(encoding="utf-8"))
    voice_id = spec["narrator_voice"][0]
    load_dotenv(ROOT / ".env")
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, get_api_key(), CreditBudget(BUDGET))
    svc.authorize_live(LIVE_CONFIRMATION)
    before = await svc.credits()
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    for seg in spec["segments"]:
        wav_p = OUT / f"{seg['id']}.wav"
        row = {"id": seg["id"], "chars": len(seg["text"])}
        if not wav_p.exists():
            res = await svc.tts(seg["text"], voice_id, source=SourceType.DEMO_LIVE)
            if res.response.generation_status is not Status.AVAILABLE or not res.wav_bytes:
                print(seg["id"], "TTS failed:", res.response.error_code)
                return 1
            x, h = decode_wav(res.wav_bytes, cfg.limits)
            wav_p.write_bytes(encode_wav_pcm16(resample(to_mono(x), h.sample_rate, 48_000), 48_000))
            row["tts_request_id"] = res.response.request_id
        x, h = decode_wav(wav_p.read_bytes(), cfg.limits)
        mono = to_mono(x)
        row["seconds"] = round(len(mono) / h.sample_rate, 2)
        pcm = float_to_pcm16(resample(mono, h.sample_rate, 24_000))
        tr = await svc.stt(pcm, source=SourceType.DEMO_LIVE)
        row["stt_status"] = tr.status.value
        row["stt_request_id"] = tr.request_id
        row["heard"] = tr.transcript
        row["wer"] = round(word_error_rate(seg["text"], tr.transcript), 3) if tr.transcript else None
        print(f"{seg['id']}: {row['seconds']} s, WER {row['wer']} | heard: {tr.transcript[:90]}")
        log.append(row)
    after = await svc.credits()
    used = before.get("remaining_credits", 0) - after.get("remaining_credits", 0)
    (VIDEO / "narration_log.json").write_text(json.dumps(
        {"voice": spec["narrator_voice"], "credits_before": before, "credits_after": after,
         "credits_used": used, "segments": log}, indent=1), encoding="utf-8")
    print("credits used:", used, "| remaining:", after.get("remaining_credits"))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--authorize", action="store_true")
    if not p.parse_args().authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    sys.exit(asyncio.run(main()))
