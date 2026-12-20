"""Replay all demo scenarios in OFFLINE mode (no key, no network) and check the
decisions (caution level and rule) match the recorded live run. The voice
result now comes from the trained detector (the live run used AASIST-L, which
reported UNCERTAIN), so it is printed, not compared. Short guidance must have
audio; detailed/simple audio is reported. Writes artifacts/approved_demo_results/
offline_dashboard_preview.html for a visual check.

Run: .venv/Scripts/python.exe scripts/verify_offline_demo.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.contracts import Mode, SourceType  # noqa: E402
from src.demo import load_scenarios  # noqa: E402
from src.gradium_client import GradiumService  # noqa: E402
from src.pipeline import FraudVoicePipeline  # noqa: E402
from src.report_view import render_report  # noqa: E402
from src.voice_detector import VoiceDetector  # noqa: E402


async def main() -> int:
    cfg = Config(mode=Mode.OFFLINE, project_root=ROOT)
    svc = GradiumService(cfg, None)                    # no key: any network attempt would be a bug
    det = VoiceDetector(cfg)
    det.load()
    pipe = FraudVoicePipeline(cfg, det, svc)
    pages, problems = [], []
    for s in load_scenarios(ROOT):
        wav = (ROOT / "artifacts/approved_demo_audio" / f"scenario_{s['id']}.wav").read_bytes()
        live = json.loads((ROOT / "artifacts/approved_demo_results" / f"scenario_{s['id']}_live_record.json").read_text())
        for mode in ("short", "detailed", "simple"):
            r = await pipe.analyze(wav, source=SourceType.DEMO_CACHED, scenario_id=s["id"], mode=mode)
            a = r.assessment
            same = (a.caution_level.value == live["assessment"]["caution_level"] and
                    a.policy_rule_id == live["assessment"]["policy_rule_id"])
            audio = r.guidance is not None and r.guidance.wav_bytes is not None
            print(f"{s['id']} {mode:8s} {a.caution_level.value:22s} rule {a.policy_rule_id:4s} "
                  f"voice={a.authenticity_status.value} ({r.acoustic.score}) match_live={same} "
                  f"transcript={r.transcript.origin.value} guidance_audio={audio}")
            if not same or (mode == "short" and not audio):
                problems.append(f"{s['id']}/{mode}")
            if mode == "short":
                pages.append(render_report(r, title=s["title"], note="saved Gradium results"))
    print("network attempts:", svc.request_count)
    out = ROOT / "artifacts/approved_demo_results/offline_dashboard_preview.html"
    out.write_text("<!DOCTYPE html><html><meta charset='utf-8'><body style='background:#eef1f7;padding:20px'>" + "<br>".join(pages) + "</body></html>",
                   encoding="utf-8")
    print("problems:", problems or "none")
    return 1 if problems or svc.request_count else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
