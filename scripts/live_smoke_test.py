"""Authorised live Gradium smoke test (Milestone 2). Uses real credits (~400).

Run:  .venv/Scripts/python.exe scripts/live_smoke_test.py --authorize
The key is read from GRADIUM_API_KEY or from fraudvoice/.env (never printed).
Writes the generated speech and a JSON record under artifacts/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio import decode_wav, float_to_pcm16, resample, to_mono  # noqa: E402
from src.config import Config, Secret, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType, Status  # noqa: E402
from src.gradium_client import (LIVE_CONFIRMATION, ArtifactCache, GradiumService, first_english_voice,  # noqa: E402
                                notebook_audio)
from src.security import CreditBudget, GatewayError  # noqa: E402
from src.text_metrics import word_error_rate  # noqa: E402

TEXT = ("This is the FraudVoice safety check. If a caller asks for money or a code, "
        "hang up and call back on a number you already trust.")


async def main() -> int:
    load_dotenv(ROOT / ".env")
    key = get_api_key()
    if key is None:
        print("GRADIUM_API_KEY is not set (env or fraudvoice/.env). Nothing was sent.")
        return 2
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, key, CreditBudget(1_000))
    svc.authorize_live(LIVE_CONFIRMATION)
    record: dict = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "origin": "LIVE"}

    try:
        before = await svc.credits()
    except GatewayError as e:
        print(f"Credits check failed: {e.code.value}")
        return 1
    voices = await svc.list_voices()
    voice = first_english_voice(voices)
    print(f"voices available: {len(voices)}; first English: {voice['name'] if voice else None}")
    if voice is None:
        return 1
    record.update(voice_uid=voice["uid"], voice_name=voice["name"], voices_listed=len(voices))

    tts = await svc.tts(TEXT, voice["uid"], source=SourceType.DEMO_LIVE)
    r = tts.response
    print(f"TTS: {r.generation_status.value} error={r.error_code.value} request_id={r.request_id} "
          f"latency_ms={r.latency_ms} sample_rate={r.sample_rate} bytes={len(tts.wav_bytes or b'')}")
    record["tts"] = r.to_dict()
    if r.generation_status is not Status.AVAILABLE:
        return 1
    cache = ArtifactCache(cfg.artifacts_dir / "approved_demo_audio")
    key_name = "smoke_" + ArtifactCache.key("tts", voice=voice["uid"], text=TEXT)
    cache.save_tts(key_name, tts, SourceType.DEMO_LIVE)
    record["tts_artifact"] = f"artifacts/approved_demo_audio/{key_name}.wav"

    samples, header = decode_wav(tts.wav_bytes, cfg.limits)
    pcm24 = float_to_pcm16(resample(to_mono(samples), header.sample_rate, 24_000))
    record["tts_audio"] = {"sample_rate": header.sample_rate, "bits": header.bits_per_sample,
                           "channels": header.channels, "duration_s": round(header.duration_s, 3)}
    stt = await svc.stt(pcm24, source=SourceType.DEMO_LIVE)
    print(f"STT: {stt.status.value} error={stt.error_code.value} request_id={stt.request_id} latency_ms={stt.latency_ms}")
    print(f"  transcript: {stt.transcript}")
    record["stt"] = stt.to_dict()
    record["round_trip_wer"] = round(word_error_rate(TEXT, stt.transcript), 4) if stt.transcript else None
    print(f"  round-trip WER vs intended text: {record['round_trip_wer']}")
    print(f"  word timestamps returned: {len(stt.segments)}")

    html = notebook_audio(tts.wav_bytes)._repr_html_()
    record["notebook_player_renders"] = "<audio" in html
    print(f"notebook audio player renders: {record['notebook_player_renders']}")

    bad = GradiumService(cfg, Secret("gd_invalid_smoke_test_key_000000"), CreditBudget(100))
    bad.authorize_live(LIVE_CONFIRMATION)
    try:
        await bad.list_voices()
        record["invalid_key_result"] = "UNEXPECTED_SUCCESS"
    except GatewayError as e:
        record["invalid_key_result"] = e.code.value
    print(f"invalid key handled as: {record['invalid_key_result']}")

    after = await svc.credits()
    record["credits_estimated_session"] = svc.budget.spent
    record["credits_authoritative_before"] = before
    record["credits_authoritative_after"] = after
    print(f"estimated credits this run: {svc.budget.spent}; provider before/after: {before} / {after}")
    record["audit"] = [e.to_dict() for e in svc.audit.events]
    out = cfg.artifacts_dir / "approved_demo_results" / "m2_smoke_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize", action="store_true", help="confirm real Gradium calls (~400 credits)")
    if not parser.parse_args().authorize:
        print("Refusing to spend credits without --authorize.")
        sys.exit(3)
    sys.exit(asyncio.run(main()))
