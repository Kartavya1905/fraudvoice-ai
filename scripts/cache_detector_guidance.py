"""Speak (and verify by listening back) the guidance texts that are new since
the trained AI-voice detector: LOW_RISK + LIKELY_SYNTHETIC adds a sentence
about the computer-generated voice. Saves them to the demo cache so the
offline notebook can play them. Part of the owner-approved 10,000-credit
detector budget (2026-12-20). Skips texts already cached.

  .venv/Scripts/python.exe scripts/cache_detector_guidance.py --authorize
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType  # noqa: E402
from src.demo import load_scenarios  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, ArtifactCache, GradiumService, TTSOutput  # noqa: E402
from src.pipeline import FraudVoicePipeline, guidance_cache_key  # noqa: E402
from src.security import CreditBudget  # noqa: E402
from src.voice_defense import compose_guidance, prepare_text, speak_guidance  # noqa: E402
from src.voice_detector import VoiceDetector  # noqa: E402


async def main() -> int:
    load_dotenv(ROOT / ".env")
    off_cfg = Config(mode=Mode.OFFLINE, project_root=ROOT)
    det = VoiceDetector(off_cfg)
    det.load()
    offline = FraudVoicePipeline(off_cfg, det, GradiumService(off_cfg, None))
    cache = ArtifactCache(ROOT / "artifacts/approved_demo_results")
    needed: dict[str, tuple[str, list[str]]] = {}
    for s in load_scenarios(ROOT):
        wav = (ROOT / f"artifacts/approved_demo_audio/scenario_{s['id']}.wav").read_bytes()
        for mode in ("short", "detailed", "simple"):
            r = await offline.analyze(wav, source=SourceType.DEMO_CACHED, scenario_id=s["id"], mode=mode, speak=False)
            text, critical = compose_guidance(r.assessment, mode)
            _, norm = prepare_text(text)
            if cache.load_tts(guidance_cache_key(norm)).wav_bytes is None:  # not cached yet
                needed[norm] = (text, critical)
    print("texts to speak:", len(needed), "chars:", sum(len(t) for t, _ in needed.values()))
    if not needed:
        return 0
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, get_api_key(), CreditBudget(1_100))
    svc.authorize_live(LIVE_CONFIRMATION)
    for norm, (text, critical) in needed.items():
        out = await speak_guidance(svc, text, critical, source=SourceType.DEMO_LIVE, verify=True)
        print(out.response.verification_status, out.response.request_id, len(text), "chars")
        if out.wav_bytes:
            cache.save_tts(guidance_cache_key(norm), TTSOutput(out.response, out.wav_bytes), SourceType.DEMO_LIVE)
    print("estimated credits:", round(svc.budget.spent), "| provider:", await svc.credits())
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--authorize", action="store_true")
    if not p.parse_args().authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    sys.exit(asyncio.run(main()))
