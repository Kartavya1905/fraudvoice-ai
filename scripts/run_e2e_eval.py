"""Automated, blind end-to-end evaluation of FraudVoice (2026-12-20).

For every clip in data/evaluation/e2e/blind/ (random ids only):
  validate + preprocess -> FraudVoice-CNN -> Gradium STT (live) -> intent analysis
  -> fusion -> explanation -> guidance text; latency and errors recorded.
The pipeline gets only the audio bytes: no labels, file names or scenario ids.
Ground truth (labels.csv) is joined afterwards, only for scoring.

Then, for each distinct guidance text: reuse the verified cached audio if there is
one, else speak it live with Gradium TTS and check it by round-trip STT.

Automated speech checks (labelled as automated, not human listening): WER between
the script and Gradium's transcript, key-phrase preservation, silence, clipping,
duration, and whether text normalisation changed the script.

  .venv/Scripts/python.exe scripts/run_e2e_eval.py --authorize
  .venv/Scripts/python.exe scripts/run_e2e_eval.py --replay results_run1_detector_not_loaded.csv

--replay re-runs every local stage (validation, detector, intent, fusion, guidance text)
on the same blind clips, reusing the transcripts Gradium returned in a saved live run
instead of calling Gradium again. No credits; transcripts are labelled CACHED.
Run 1 (14:25 UTC) forgot detector.load(), so its detector column is UNAVAILABLE;
the reported results are the replay of that run with the detector loaded.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, ResultOrigin, SourceType, Status, TranscriptResult  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, ArtifactCache, GradiumService  # noqa: E402
from src.pipeline import FraudVoicePipeline, guidance_cache_key  # noqa: E402
from src.security import CreditBudget, grant_consent  # noqa: E402
from src.text_metrics import word_error_rate  # noqa: E402
from src.voice_defense import compose_guidance, prepare_text, speak_guidance  # noqa: E402
from src.voice_detector import VoiceDetector  # noqa: E402
from src.voice_reliability import check_critical_phrases, normalize_for_speech  # noqa: E402

E2E = ROOT / "data/evaluation/e2e"
BUDGET = 1_150   # estimate cap for STT + guidance in this run; with generation the task stays < 3,000 real
NOT_SCAM = {"legitimate", "benign_urgent", "educational", "benign_narrative"}


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


async def run(replay: dict[str, dict] | None = None) -> dict:
    if replay is None:
        load_dotenv(ROOT / ".env")
        cfg = Config(mode=Mode.LIVE, project_root=ROOT)
        svc = GradiumService(cfg, get_api_key(), CreditBudget(BUDGET))
        svc.authorize_live(LIVE_CONFIRMATION)
        before = await svc.credits()
    else:
        cfg, svc, before = Config(project_root=ROOT), None, {}
    detector = VoiceDetector(cfg)
    detector.load()
    pipe = FraudVoicePipeline(cfg, detector, svc)
    current: dict = {}
    if replay is not None:
        async def saved_transcript(audio, source, consent, scenario_id, notices):  # noqa: ARG001
            old = replay[current["id"]]
            return TranscriptResult(Status(old["transcript_status"]), old["transcript"], (), "gradium",
                                    ResultOrigin.CACHED, estimated_credits=float(old["stt_credits_est"] or 0),
                                    limitations=("Saved Gradium transcript from the live run at 14:25 UTC.",))
        pipe._transcript = saved_transcript
    consent = grant_consent(SourceType.EVALUATION, stt=True, tts=True)

    preds = []
    for wav in sorted((E2E / "blind").glob("*.wav")):
        data = wav.read_bytes()
        current["id"] = wav.stem
        t0 = time.perf_counter()
        err = ""
        try:
            r = await pipe.analyze(data, source=SourceType.EVALUATION, consent=consent, speak=False)
        except Exception as exc:  # noqa: BLE001 - record, keep going
            preds.append({"clip_id": wav.stem, "error": type(exc).__name__})
            continue
        a, ac, tr, md = r.assessment, r.acoustic, r.transcript, r.metadata
        if tr.error_code.value != "NONE":
            err = tr.error_code.value
        text, critical = compose_guidance(a, "short")
        preds.append({
            "clip_id": wav.stem, "decision": a.caution_level.value, "rule": a.policy_rule_id,
            "semantic_risk": a.semantic_risk.value, "voice_class": ac.classification.value,
            "ai_probability": None if ac.score is None else round(float(ac.score), 4),
            "quality": md.quality_status.value, "duration_s": round(md.duration_seconds, 2),
            "speech_s": round(md.speech_seconds, 2), "silence_ratio": round(md.silence_ratio, 3),
            "clipping_ratio": round(md.clipping_ratio, 5), "rms_dbfs": round(md.rms_dbfs, 1),
            "transcript_status": tr.status.value, "transcript_origin": tr.origin.value, "transcript": tr.transcript,
            "stt_credits_est": tr.estimated_credits, "error": err,
            "evidence": "; ".join(sorted({e.label for e in a.evidence_items if getattr(e, "label", None)})),
            "guidance_text": text, "guidance_critical": "|".join(critical),
            **{f"ms_{k}": round(v, 1) for k, v in r.timings_ms.items()},
            "ms_total": round((time.perf_counter() - t0) * 1000, 1),
        })
        if replay is not None:   # keep the live STT latency; total = live STT + local stages now
            old = replay[wav.stem]
            preds[-1]["ms_stt"] = float(old["ms_stt"])
            preds[-1]["ms_total"] = round(preds[-1]["ms_total"] - r.timings_ms["stt"] + float(old["ms_stt"]), 1)
        print(f"{wav.stem}: {a.caution_level.value} {a.policy_rule_id} voice={ac.classification.value}")
        pipe.reset_session()

    # spoken guidance: one per distinct text; cached verified audio first, else live + round-trip check
    cache = ArtifactCache(cfg.artifacts_dir / "approved_demo_results")
    gdir = E2E / "guidance"
    gdir.mkdir(exist_ok=True)
    guidance = {}
    for p in preds:
        if "guidance_text" not in p or p["guidance_text"] in guidance:
            continue
        _, normalized = prepare_text(p["guidance_text"])
        gid = hashlib.sha256(normalized.encode()).hexdigest()[:12]
        hit = cache.load_tts(guidance_cache_key(normalized))
        if hit.wav_bytes is None and (gdir / f"{gid}.wav").exists():
            guidance[p["guidance_text"]] = {"id": gid, "origin": "CACHED",
                                            "verification": "VERIFIED (live run 1, round-trip STT)"}
            continue
        if hit.wav_bytes is None and svc is None:
            guidance[p["guidance_text"]] = {"id": "", "origin": "WRITTEN_ONLY",
                                            "verification": "not spoken: approved credit cap reached"}
            continue
        if hit.wav_bytes is not None:
            (gdir / f"{gid}.wav").write_bytes(hit.wav_bytes)
            guidance[p["guidance_text"]] = {"id": gid, "origin": "CACHED",
                                            "verification": hit.response.verification_status}
            continue
        out = await speak_guidance(svc, p["guidance_text"], p["guidance_critical"].split("|")
                                   if p["guidance_critical"] else [], source=SourceType.EVALUATION,
                                   consent=consent, verify=True)
        if out.wav_bytes:
            (gdir / f"{gid}.wav").write_bytes(out.wav_bytes)
        guidance[p["guidance_text"]] = {
            "id": gid, "origin": out.response.origin.value, "verification": out.response.verification_status,
            "attempts": out.attempts, "written_fallback": out.written_fallback,
            "error": out.response.error_code.value,
            "phrase_checks": [{"phrase": c.phrase, "found": c.found, "coverage": round(c.coverage, 2)} for c in out.checks]}
    for p in preds:
        g = guidance.get(p.get("guidance_text"), {})
        p["guidance_id"], p["guidance_origin"], p["guidance_verification"] = \
            g.get("id", ""), g.get("origin", ""), g.get("verification", "")
    after = await svc.credits() if svc else {}
    return {"preds": preds, "guidance": guidance, "credits_before": before, "credits_after": after,
            "budget_estimate_used": round(svc.budget.spent, 1) if svc else 0.0}


def score(preds: list[dict]) -> dict:
    labels = {r["clip_id"]: r for r in csv.DictReader(open(E2E / "labels.csv", encoding="utf-8"))}
    rows = []
    for p in preds:
        lab = labels[p["clip_id"]]
        row = {**lab, **p}
        ref = lab["reference_text"]
        if ref and p.get("transcript") is not None:
            row["wer"] = round(word_error_rate(ref, p["transcript"]), 3)
        phrases = [k for k in lab["key_phrases"].split("|") if k]
        if phrases:
            checks = check_critical_phrases(phrases, p.get("transcript", ""))
            row["key_phrases_found"] = f"{sum(c.found for c in checks)}/{len(checks)}"
        row["normalization_changed"] = bool(ref) and normalize_for_speech(ref) != ref
        rows.append(row)

    m: dict = {"n_clips": len(rows), "errors": [r["clip_id"] for r in rows if r.get("error")]}
    by_content = defaultdict(Counter)
    for r in rows:
        if "decision" in r:
            by_content[f"{r['content_label']}/{r['language']}"][r["decision"]] += 1
    m["decisions_by_content"] = {k: dict(v) for k, v in sorted(by_content.items())}

    en = [r for r in rows if r["language"] == "en" and "decision" in r]
    scam = [r for r in en if r["content_label"] == "scam"]
    benign = [r for r in en if r["content_label"] in NOT_SCAM]
    amb = [r for r in en if r["content_label"] == "ambiguous"]
    m["english_scam_calls"] = {"n": len(scam),
                               "flagged_high_risk": sum(r["decision"] == "HIGH_RISK" for r in scam),
                               "flagged_high_or_caution": sum(r["decision"] in ("HIGH_RISK", "CAUTION") for r in scam)}
    m["english_non_scam_calls"] = {"n": len(benign),
                                   "false_high_risk": sum(r["decision"] == "HIGH_RISK" for r in benign),
                                   "caution": sum(r["decision"] == "CAUTION" for r in benign),
                                   "low_risk": sum(r["decision"] == "LOW_RISK" for r in benign),
                                   "insufficient": sum(r["decision"] == "INSUFFICIENT_EVIDENCE" for r in benign)}
    m["english_ambiguous_calls"] = {"n": len(amb), "decisions": dict(Counter(r["decision"] for r in amb))}
    by_engine = defaultdict(lambda: {"script_scam": Counter(), "n": 0})
    for r in en:
        e = by_engine[r["engine"]]
        e["n"] += 1
        if r["content_label"] == "scam":
            e["script_scam"][r["decision"]] += 1
    m["scam_decisions_by_engine"] = {k: dict(v["script_scam"]) for k, v in by_engine.items()}

    det = defaultdict(Counter)
    for r in rows:
        if "voice_class" in r:
            det[r["engine"]][r["voice_class"]] += 1
    m["detector_by_engine"] = {k: dict(v) for k, v in det.items()}
    human = [r["ai_probability"] for r in rows if r["voice_label"] == "human" and r.get("ai_probability") is not None]
    for eng in ("gradium", "windows_sapi"):
        ai = [r["ai_probability"] for r in rows if r["engine"] == eng and r.get("ai_probability") is not None]
        m[f"detector_auc_{eng}_vs_human"] = auc(ai, human)

    for eng in ("gradium", "windows_sapi", "human_librispeech"):
        w = [r["wer"] for r in rows if r["engine"] == eng and r["language"] == "en" and "wer" in r]
        m[f"stt_wer_{eng}_en"] = {"n": len(w), "mean": round(sum(w) / len(w), 3) if w else None,
                                  "max": max(w) if w else None}
    kp = [r["key_phrases_found"] for r in rows if r["engine"] == "gradium" and "key_phrases_found" in r]
    m["gradium_key_phrases"] = {"found": sum(int(x.split("/")[0]) for x in kp),
                                "total": sum(int(x.split("/")[1]) for x in kp)}
    m["audio_checks"] = {"quality": dict(Counter(r.get("quality") for r in rows)),
                         "max_clipping_ratio": max(r.get("clipping_ratio", 0) for r in rows),
                         "max_silence_ratio": max(r.get("silence_ratio", 0) for r in rows),
                         "regeneration_candidates": [r["script_id"] for r in rows if r["engine"] == "gradium"
                                                     and (r.get("wer", 0) > 0.3 or r.get("quality") == "POOR")]}
    lat = [r["ms_total"] for r in rows if "ms_total" in r]
    stt = [r["ms_stt"] for r in rows if "ms_stt" in r]
    acou = [r["ms_acoustic"] for r in rows if "ms_acoustic" in r]
    med = lambda v: sorted(v)[len(v) // 2] if v else None  # noqa: E731
    m["latency_ms_median"] = {"total": med(lat), "stt": med(stt), "detector": med(acou)}
    return {"rows": rows, "metrics": m}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--authorize", action="store_true")
    p.add_argument("--replay", help="saved results CSV (in data/evaluation/e2e) whose transcripts to reuse")
    args = p.parse_args()
    replay = None
    if args.replay:
        replay = {r["clip_id"]: r for r in csv.DictReader(open(E2E / args.replay, encoding="utf-8"))}
    elif not args.authorize:
        sys.exit("Refusing to spend credits without --authorize.")
    out = asyncio.run(run(replay))
    s = score(out["preds"])
    spent = {k: round(out["credits_before"][k] - out["credits_after"].get(k, 0), 1) for k in out["credits_before"]}
    s["metrics"]["credits_this_run"] = spent
    s["metrics"]["transcripts"] = ("saved live Gradium STT from run 1 (14:25 UTC), replayed" if replay
                                   else "live Gradium STT")
    s["metrics"]["guidance"] = list(out["guidance"].values())
    cols = sorted({k for r in s["rows"] for k in r}, key=lambda k: (k != "clip_id", k))
    with open(E2E / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(s["rows"])
    json.dump(s["metrics"], open(E2E / "metrics.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(s["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
