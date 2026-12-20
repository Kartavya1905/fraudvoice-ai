"""Pack everything the notebook needs offline into build/fraudvoice_assets.zip.

Contents: the trained AI-voice detector (weights + report), demo scenarios and audio,
cached Gradium transcripts, the 8 "short" guidance clips and 5 follow-up
clips (resampled 48 kHz -> 16 kHz to keep the notebook small; metadata keeps
the original hash), live run records, and evaluation JSONs.
Run: .venv/Scripts/python.exe scripts/package_assets.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio import decode_wav, encode_wav_pcm16, resample, to_mono  # noqa: E402
from src.config import Config  # noqa: E402
from src.pipeline import guidance_cache_key  # noqa: E402
from src.voice_defense import prepare_text  # noqa: E402

OUT = ROOT / "build" / "fraudvoice_assets.zip"
RES = ROOT / "artifacts" / "approved_demo_results"
EVAL_FILES = ["acoustic_eval.json", "semantic_eval_dev.json", "semantic_eval_test.json", "robustness_eval.json",
              "gradium_stt_eval.json", "gradium_ablation_eval.json", "gradium_kit_eval.json", "semantic_rules_frozen.sha256", "e2e_eval.json"]
# two example clips from the blind end-to-end test set (same script, two AI engines)
E2E_SAMPLES = {"e2e_scam_bank_code_gradium.wav": "data/evaluation/e2e/source/gradium/scam_bank_code.wav",
               "e2e_scam_bank_code_windows.wav": "data/evaluation/e2e/source/sapi/sapi_scam_bank_code.wav"}


def current_short_guidance(scen: list[dict]) -> dict[str, str]:
    """Normalised short guidance text each scenario produces with the current detector and rules."""
    import asyncio

    from src.contracts import Mode, SourceType
    from src.gradium_client import GradiumService
    from src.pipeline import FraudVoicePipeline
    from src.voice_defense import compose_guidance
    from src.voice_detector import VoiceDetector

    async def run() -> dict[str, str]:
        cfg = Config(mode=Mode.OFFLINE, project_root=ROOT)
        det = VoiceDetector(cfg)
        det.load()
        pipe = FraudVoicePipeline(cfg, det, GradiumService(cfg, None))
        out = {}
        for s in scen:
            wav = (ROOT / f"artifacts/approved_demo_audio/scenario_{s['id']}.wav").read_bytes()
            r = await pipe.analyze(wav, source=SourceType.DEMO_CACHED, scenario_id=s["id"], speak=False)
            out[s["id"]] = prepare_text(compose_guidance(r.assessment, "short")[0])[1]
        return out

    return asyncio.run(run())


def main() -> int:
    cfg = Config(project_root=ROOT)
    OUT.parent.mkdir(exist_ok=True)
    files: dict[str, bytes] = {}
    for p in ("models/voice_detector.pt", "models/voice_detector_report.json", "data/demo/scenarios.json"):
        files[p] = (ROOT / p).read_bytes()
    scen = json.loads((ROOT / "data/demo/scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    keys = []
    short_text = current_short_guidance(scen)  # the detector can change the guidance text (AI-voice note)
    for s in scen:
        sid = s["id"]
        files[f"artifacts/approved_demo_audio/scenario_{sid}.wav"] = (ROOT / f"artifacts/approved_demo_audio/scenario_{sid}.wav").read_bytes()
        files[f"artifacts/approved_demo_results/stt_{sid}.json"] = (RES / f"stt_{sid}.json").read_bytes()
        rec = json.loads((RES / f"scenario_{sid}_live_record.json").read_text(encoding="utf-8"))
        files[f"artifacts/approved_demo_results/scenario_{sid}_live_record.json"] = json.dumps(rec, indent=1).encode()
        keys.append(guidance_cache_key(short_text[sid]))
        for q in rec.get("follow_ups", {}).values():
            keys.append(guidance_cache_key(prepare_text(q["text"])[1]))
    for k in keys:
        meta = json.loads((RES / f"{k}.json").read_text(encoding="utf-8"))
        wav = (RES / f"{k}.wav").read_bytes()
        x, h = decode_wav(wav, cfg.limits)
        small = encode_wav_pcm16(resample(to_mono(x), h.sample_rate, 16_000), 16_000)
        meta.update(original_wav_sha256=meta["wav_sha256"], original_sample_rate=h.sample_rate,
                    wav_sha256=hashlib.sha256(small).hexdigest(), sample_rate=16_000,
                    packaging_note="resampled from the original Gradium 48 kHz output for embedding")
        files[f"artifacts/approved_demo_results/{k}.json"] = json.dumps(meta, indent=1).encode()
        files[f"artifacts/approved_demo_results/{k}.wav"] = small
    for f in EVAL_FILES:
        files[f"artifacts/evaluation/{f}"] = (ROOT / "artifacts/evaluation" / f).read_bytes()
    for name, src in E2E_SAMPLES.items():
        files[f"artifacts/evaluation/{name}"] = (ROOT / src).read_bytes()
    manifest = {p: hashlib.sha256(b).hexdigest() for p, b in sorted(files.items())}
    files["ASSET_MANIFEST.json"] = json.dumps(manifest, indent=1).encode()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p, b in sorted(files.items()):
            z.writestr(p, b)
    raw = sum(len(b) for b in files.values())
    print(f"{len(files)} files, raw {raw / 1e6:.2f} MB, zip {OUT.stat().st_size / 1e6:.2f} MB, guidance clips {len(keys)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
