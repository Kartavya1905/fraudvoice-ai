"""Build the approved demo assets with LIVE Gradium calls (~10k credits).

For each scenario: produce the audio (Gradium TTS or LibriSpeech), run the full
pipeline live (STT, acoustic, semantic, fusion, guidance TTS + round-trip
check) in short, detailed and simple modes, and cache every genuine output so
the notebook's offline mode can replay them labelled CACHED.

Run: .venv/Scripts/python.exe scripts/build_demo_assets.py --authorize [--only s4]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.acoustic import AcousticDetector  # noqa: E402
from src.audio import decode_wav, encode_wav_pcm16, resample, to_mono  # noqa: E402
from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType, Status  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, ArtifactCache, GradiumService, TTSOutput  # noqa: E402
from src.pipeline import FraudVoicePipeline, guidance_cache_key  # noqa: E402
from src.security import CreditBudget  # noqa: E402
from src.voice_defense import FOLLOW_UPS, answer_follow_up, prepare_text, speak_guidance  # noqa: E402

AUDIO_DIR = ROOT / "artifacts" / "approved_demo_audio"
RESULTS = ROOT / "artifacts" / "approved_demo_results"
ARCHIVE = ROOT / "data/raw/librispeech_partial/test-clean.part.tar.gz"


def librispeech_clip(speaker: str) -> tuple[np.ndarray, str, str]:
    """First unused utterance (6-12 s) of a dev-split speaker from the partial archive."""
    import soundfile as sf
    used = {r["utt_id"] for r in csv.DictReader(open(ROOT / "data/processed/librispeech/librispeech_subset.csv"))}
    pat = re.compile(rf"^LibriSpeech/test-clean/{speaker}/(\d+)/({speaker}-\1-\d{{4}})\.flac$")
    trans_pat = re.compile(rf"^LibriSpeech/test-clean/{speaker}/(\d+)/{speaker}-\1\.trans\.txt$")
    flacs, texts = {}, {}
    try:
        with tarfile.open(ARCHIVE, "r|gz") as tar:
            for m in tar:
                if not m.isfile() or m.size > 8_000_000:
                    continue
                fm, tm = pat.match(m.name), trans_pat.match(m.name)
                if fm and fm.group(2) not in used:
                    flacs[fm.group(2)] = tar.extractfile(m).read()
                elif tm:
                    for line in tar.extractfile(m).read().decode().splitlines():
                        k, _, v = line.partition(" ")
                        texts[k] = v
    except (EOFError, tarfile.ReadError, zlib.error, OSError):
        pass
    for uid in sorted(flacs):
        if uid in texts:
            x, sr = sf.read(io.BytesIO(flacs[uid]), dtype="float32")
            if 6 <= len(x) / sr <= 12:
                return resample(x, sr, 16_000), uid, texts[uid]
    raise SystemExit(f"no unused clip for speaker {speaker}")


def degrade(x: np.ndarray, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    speech_rms = float(np.sqrt(np.mean(x ** 2)))
    noisy = x + rng.standard_normal(len(x)).astype(np.float32) * speech_rms  # 0 dB SNR
    return np.clip(noisy * 3.0, -1, 1).astype(np.float32)                   # plus clipping


async def main(only: str | None) -> int:
    load_dotenv(ROOT / ".env")
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, get_api_key(), CreditBudget(14_000))
    svc.authorize_live(LIVE_CONFIRMATION)
    det = AcousticDetector(cfg)
    det.load()
    cache = ArtifactCache(RESULTS)
    pipe = FraudVoicePipeline(cfg, det, svc, cache)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = json.loads((ROOT / "data/demo/scenarios.json").read_text(encoding="utf-8"))
    before = await svc.credits()
    for s in scenarios["scenarios"]:
        if only and s["id"] != only:
            continue
        wav_path = AUDIO_DIR / f"scenario_{s['id']}.wav"
        if not wav_path.exists():
            if s["audio_kind"].startswith("gradium"):
                out = await svc.tts(s["text"], s["voice"][0], source=SourceType.DEMO_LIVE)
                assert out.wav_bytes, out.response.error_code
                x, h = decode_wav(out.wav_bytes, cfg.limits)
                wav = encode_wav_pcm16(resample(to_mono(x), h.sample_rate, 16_000), 16_000)
                s["tts_request_id"] = out.response.request_id
            else:
                x, uid, ref = librispeech_clip(s["speaker"])
                if s["audio_kind"] == "librispeech_degraded":
                    x = degrade(x)
                wav = encode_wav_pcm16(x, 16_000)
                s["librispeech_utt"], s["reference_transcript"] = uid, ref
            wav_path.write_bytes(wav)
            s["audio_sha256"] = hashlib.sha256(wav).hexdigest()
        wav = wav_path.read_bytes()
        record = {"scenario": s["id"], "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "origin": "LIVE", "modes": {}}
        for mode in ("short", "detailed", "simple"):
            res = await pipe.analyze(wav, source=SourceType.DEMO_LIVE, scenario_id=s["id"], mode=mode,
                                     verify=True, save_to_cache=True)
            g = res.guidance
            record["modes"][mode] = {"guidance_text": res.guidance_text,
                                     "guidance": g.response.to_dict() if g else None,
                                     "checks": [c.__dict__ for c in (g.checks if g else [])],
                                     "written_fallback": g.written_fallback if g else True}
            if mode == "short":
                record.update(transcript=res.transcript.to_dict(), acoustic=res.acoustic.to_dict(),
                              assessment=res.assessment.to_dict(), quality=res.metadata.to_dict(),
                              semantic_categories=list(res.semantic.direct_categories) if res.semantic else None,
                              timings_ms=res.timings_ms)
            print(f"{s['id']} {mode}: {res.assessment.caution_level.value} rule={res.assessment.policy_rule_id} "
                  f"auth={res.assessment.authenticity_status.value} guidance={g.response.verification_status if g else None}")
        if s["id"] == "s4":  # spoken follow-up answers for the headline scenario
            record["follow_ups"] = {}
            for qid in FOLLOW_UPS:
                text = answer_follow_up(qid, res.assessment, res.metadata.quality_status)
                out = await speak_guidance(svc, text, [], source=SourceType.DEMO_LIVE, verify=False)
                if out.wav_bytes:
                    _, norm = prepare_text(text)
                    cache.save_tts(guidance_cache_key(norm), TTSOutput(out.response, out.wav_bytes), SourceType.DEMO_LIVE)
                record["follow_ups"][qid] = {"text": text, "request_id": out.response.request_id,
                                             "status": out.response.generation_status.value}
        (RESULTS / f"scenario_{s['id']}_live_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (ROOT / "data/demo/scenarios.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
    after = await svc.credits()
    print(f"estimated credits: {svc.budget.spent}; provider {before} -> {after}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--authorize", action="store_true")
    p.add_argument("--only")
    a = p.parse_args()
    if not a.authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    sys.exit(asyncio.run(main(a.only)))
