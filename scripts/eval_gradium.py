"""M6 Gradium evaluations (LIVE, uses credits).

  stt       WER of Gradium STT on the LibriSpeech TEST subset (20 clips), clean and with
            white noise at 10 dB SNR (~700 credits).
  kit       TTS on the contest kit: each passage spoken as ORIGINAL and as NORMALISED text,
            round-trip STT, canonical WER and critical-token preservation (~16k credits).
  ablation  Intent TEST texts spoken by the 4 test voices + LibriSpeech test clips, through
            the real audio pipeline; compares acoustic-only, oracle authenticity,
            semantic-only and fused decisions on one target: "suspicious" (~5k credits).

Run: .venv/Scripts/python.exe scripts/eval_gradium.py <stt|kit|ablation> --authorize
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.acoustic import AcousticDetector  # noqa: E402
from src.audio import (decode_wav, encode_wav_pcm16, float_to_pcm16, load_audio_bytes, prepare_representations,  # noqa: E402
                       resample, to_mono)
from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Authenticity, CautionLevel, Mode, SemanticRisk, SourceType, Status  # noqa: E402
from src.evaluation import binary_report  # noqa: E402
from src.fusion import fuse  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, GradiumService  # noqa: E402
from src.security import CreditBudget  # noqa: E402
from src.semantic import analyze_transcript  # noqa: E402
from src.text_metrics import edit_distance, normalize_words, word_error_rate  # noqa: E402
from src.voice_reliability import normalize_for_speech, phrase_coverage  # noqa: E402

OUT = ROOT / "artifacts" / "evaluation"
RAW = ROOT / "data" / "raw"
KIT_VOICE = ("3ZFJotntJMBwFIHQ", "Owen")
TEST_VOICES = [("Tlp11Ya34Q22gf67", "Nora"), ("xFGFwDSb5qLK7wGh", "Elliot"), ("MsHBgVs7A2gIyIaY", "Tamsin"),
               ("kfzLbcdE_yXgLeUI", "Archie")]


def canon(text: str) -> list[str]:
    """Canonical spoken-form words, so '$12.49' and 'twelve dollars and forty-nine cents' compare equal."""
    return normalize_words(normalize_for_speech(text).replace("-", " "))


def canon_wer(ref: str, hyp: str) -> float:
    r, h = canon(ref), canon(hyp)
    return edit_distance(r, h) / max(1, len(r))


TOKEN = re.compile(r"[$#]?\d[\d,./:%-]*\w*|\b[A-Z]{2,}\b|(?<=[a-z,;:] )[A-Z][a-zà-ÿ]+(?:-[A-Z][a-z]+)?")


def critical_tokens(text: str) -> list[str]:
    return list(dict.fromkeys(t.strip(".,") for t in TOKEN.findall(text) if t.strip(".,")))


def service() -> tuple[Config, GradiumService]:
    load_dotenv(ROOT / ".env")
    cfg = Config(mode=Mode.LIVE, project_root=ROOT)
    svc = GradiumService(cfg, get_api_key(), CreditBudget(30_000))
    svc.authorize_live(LIVE_CONFIRMATION)
    return cfg, svc


async def tts_roundtrip(cfg, svc, text, voice, source=SourceType.EVALUATION, sensitive=True):
    out = await svc.tts(text, voice, source=source, allow_sensitive_eval_text=sensitive)
    if out.wav_bytes is None:
        return out, None, None
    x, h = decode_wav(out.wav_bytes, cfg.limits)
    mono = to_mono(x)
    tr = await svc.stt(float_to_pcm16(resample(mono, h.sample_rate, 24_000)), source=source)
    return out, tr, (mono, h.sample_rate)


# --------------------------------------------------------------------------- STT
async def run_stt() -> dict:
    cfg, svc = service()
    rows = [r for r in csv.DictReader(open(ROOT / "data/processed/librispeech/librispeech_subset.csv", encoding="utf-8"))
            if r["split"] == "test"]
    rng = np.random.default_rng(10)
    items = []
    for r in rows:
        audio = load_audio_bytes((ROOT / "data/processed/librispeech/wav" / f"{r['utt_id']}.wav").read_bytes(),
                                 SourceType.EVALUATION, cfg)
        x = audio.samples
        rms = float(np.sqrt(np.mean(x ** 2)))
        noisy = np.clip(x + rng.standard_normal(len(x)).astype(np.float32) * rms / (10 ** (10 / 20)), -1, 1)
        for cond, sig in (("clean", x), ("noise_10db", noisy)):
            pcm = float_to_pcm16(resample(sig, 16_000, 24_000))
            tr = await svc.stt(pcm, source=SourceType.EVALUATION)
            items.append({"utt_id": r["utt_id"], "speaker": r["speaker"], "condition": cond, "status": tr.status.value,
                          "reference": r["transcript"], "hypothesis": tr.transcript,
                          "wer": word_error_rate(r["transcript"], tr.transcript) if tr.transcript else 1.0,
                          "latency_ms": tr.latency_ms, "audio_s": float(r["duration_s"]), "request_id": tr.request_id})
            print(f"{r['utt_id']} {cond}: WER {items[-1]['wer']:.3f}")
    summary = {}
    for cond in ("clean", "noise_10db"):
        it = [i for i in items if i["condition"] == cond]
        errs = sum(edit_distance(normalize_words(i["reference"]), normalize_words(i["hypothesis"])) for i in it)
        words = sum(len(normalize_words(i["reference"])) for i in it)
        summary[cond] = {"n": len(it), "corpus_wer": errs / words, "mean_wer": float(np.mean([i["wer"] for i in it])),
                         "completed": sum(i["status"] == "AVAILABLE" for i in it),
                         "mean_latency_ms": float(np.mean([i["latency_ms"] or 0 for i in it])),
                         "real_time_factor": float(np.sum([i["latency_ms"] or 0 for i in it]) / 1000 / np.sum([i["audio_s"] for i in it]))}
    return {"summary": summary, "items": items, "credits_est": svc.budget.spent}


# --------------------------------------------------------------------------- KIT
async def run_kit() -> dict:
    cfg, svc = service()
    passages = [json.loads(l) for l in open(RAW / "kit/public-sample.jsonl", encoding="utf-8")]
    convs = [json.loads(l) for l in open(RAW / "kit/conversation-sample.jsonl", encoding="utf-8")]
    for c in convs:
        for i, t in enumerate(c["turns"]):
            passages.append({"id": f"{c['id']}-t{i + 1}", "kind": f"conversation:{c['scenario']}", "text": t["text"]})
    audio_dir = RAW / "kit_tts"
    audio_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for p in passages:
        norm = normalize_for_speech(p["text"])
        toks = critical_tokens(p["text"])
        for cond, text in (("original", p["text"]), ("normalized", norm)):
            if cond == "normalized" and norm == p["text"]:
                items.append(dict(items[-1], condition="normalized", same_as_original=True))
                continue
            out, tr, audio = await tts_roundtrip(cfg, svc, text, KIT_VOICE[0])
            hyp = tr.transcript if tr else ""
            if audio is not None:
                (audio_dir / f"{p['id']}_{cond}.wav").write_bytes(encode_wav_pcm16(resample(audio[0], audio[1], 16_000), 16_000))
            hyp_c = canon(hyp)
            preserved = {t: phrase_coverage(" ".join(canon(t)), hyp_c) >= 1.0 for t in toks}
            items.append({"id": p["id"], "kind": p["kind"], "condition": cond, "text_sent": text,
                          "tts_status": out.response.generation_status.value, "tts_request_id": out.response.request_id,
                          "tts_latency_ms": out.response.latency_ms, "stt_request_id": tr.request_id if tr else None,
                          "transcript": hyp, "canonical_wer": canon_wer(p["text"], hyp) if hyp else 1.0,
                          "critical_tokens": len(toks), "critical_preserved": sum(preserved.values()),
                          "missed_tokens": [t for t, ok in preserved.items() if not ok],
                          "audio_s": round(len(audio[0]) / audio[1], 2) if audio else None, "same_as_original": False})
            print(f"{p['id']} {cond}: cWER {items[-1]['canonical_wer']:.3f} tokens {items[-1]['critical_preserved']}/{len(toks)}")
    summary = {}
    for cond in ("original", "normalized"):
        it = [i for i in items if i["condition"] == cond]
        summary[cond] = {"n": len(it), "mean_canonical_wer": float(np.mean([i["canonical_wer"] for i in it])),
                         "critical_tokens": int(sum(i["critical_tokens"] for i in it)),
                         "critical_preserved": int(sum(i["critical_preserved"] for i in it)),
                         "tts_success": sum(i["tts_status"] == "AVAILABLE" for i in it)}
        summary[cond]["preservation_rate"] = summary[cond]["critical_preserved"] / max(1, summary[cond]["critical_tokens"])
    by_kind = {}
    for i in items:
        k = by_kind.setdefault(i["kind"].split(":")[0], {"original": [], "normalized": []})
        k[i["condition"]].append(i["canonical_wer"])
    summary["by_kind_mean_cwer"] = {k: {c: round(float(np.mean(v[c])), 3) for c in v} for k, v in by_kind.items()}
    return {"summary": summary, "items": items, "voice": KIT_VOICE, "credits_est": svc.budget.spent,
            "note": "Round-trip STT mixes TTS and STT errors; flagged items need human listening."}


# --------------------------------------------------------------------------- ABLATION
async def run_ablation() -> dict:
    cfg, svc = service()
    det = AcousticDetector(cfg)
    det.load()
    intents = [json.loads(l) for l in open(ROOT / "data/evaluation/intent_set.jsonl", encoding="utf-8")]
    intents = [r for r in intents if r["split"] == "test"]
    clips = []
    for i, r in enumerate(intents):
        voice = TEST_VOICES[i % 4]
        out = await svc.tts(r["text"], voice[0], source=SourceType.EVALUATION)
        x, h = decode_wav(out.wav_bytes, cfg.limits)
        clips.append({"id": r["id"], "label": r["label"], "synthetic": True, "voice": voice[1],
                      "wav": encode_wav_pcm16(resample(to_mono(x), h.sample_rate, 16_000), 16_000),
                      "reference_text": r["text"], "tts_request_id": out.response.request_id})
    for r in csv.DictReader(open(ROOT / "data/processed/librispeech/librispeech_subset.csv", encoding="utf-8")):
        if r["split"] == "test":
            clips.append({"id": r["utt_id"], "label": "legit", "synthetic": False, "voice": f"human:{r['speaker']}",
                          "wav": (ROOT / "data/processed/librispeech/wav" / f"{r['utt_id']}.wav").read_bytes(),
                          "reference_text": r["transcript"].lower()})
    rows = []
    for c in clips:
        audio = prepare_representations(load_audio_bytes(c["wav"], SourceType.EVALUATION, cfg), cfg)
        ac = det.analyze(audio)
        tr = await svc.stt(audio.representations["stt_pcm16"], source=SourceType.EVALUATION)
        sem = analyze_transcript(tr.transcript, tr.segments) if tr.status in (Status.AVAILABLE, Status.INSUFFICIENT_EVIDENCE) else None
        fused = fuse(ac, tr, sem, audio.metadata.quality_status)
        sem_ref = analyze_transcript(c["reference_text"])
        rows.append({"id": c["id"], "label": c["label"], "synthetic": c["synthetic"], "voice": c["voice"],
                     "acoustic_class": ac.classification.value, "acoustic_score": ac.score,
                     "transcript": tr.transcript, "stt_wer": word_error_rate(c["reference_text"], tr.transcript) if tr.transcript else 1.0,
                     "semantic_risk_stt": sem.risk.value if sem else "UNAVAILABLE", "semantic_risk_reference": sem_ref.risk.value,
                     "fused": fused.caution_level.value, "rule": fused.policy_rule_id,
                     "stt_request_id": tr.request_id, "tts_request_id": c.get("tts_request_id")})
        print(f"{c['id']} {c['label']} synth={c['synthetic']} -> fused {fused.caution_level.value}")
    y = [1 if r["label"] == "suspicious" else 0 for r in rows]
    systems = {
        "A_acoustic_only": [1 if r["acoustic_class"] == Authenticity.LIKELY_SYNTHETIC.value else 0 for r in rows],
        "A_star_oracle_authenticity": [1 if r["synthetic"] else 0 for r in rows],
        "B_semantic_only_on_stt": [1 if r["semantic_risk_stt"] in (SemanticRisk.HIGH.value, SemanticRisk.MEDIUM.value) else 0 for r in rows],
        "B_ref_semantic_on_reference_text": [1 if r["semantic_risk_reference"] in (SemanticRisk.HIGH.value, SemanticRisk.MEDIUM.value) else 0 for r in rows],
        "C_fused": [1 if r["fused"] in (CautionLevel.HIGH_RISK.value, CautionLevel.CAUTION.value) else 0 for r in rows],
    }
    return {"target": "suspicious (1) vs legit/ambiguous (0)", "n": len(rows), "positives": sum(y),
            "systems": {k: binary_report(y, v) for k, v in systems.items()},
            "fused_distribution": {lvl: sum(r["fused"] == lvl for r in rows) for lvl in {r["fused"] for r in rows}},
            "rows": rows, "credits_est": svc.budget.spent}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["stt", "kit", "ablation"])
    ap.add_argument("--authorize", action="store_true")
    a = ap.parse_args()
    if not a.authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    t0 = time.time()
    res = asyncio.run({"stt": run_stt, "kit": run_kit, "ablation": run_ablation}[a.task]())
    res["run_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["wall_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"gradium_{a.task}_eval.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res.get("summary", res.get("systems")), indent=1))
    print("estimated credits:", res["credits_est"])
