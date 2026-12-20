# FraudVoice AI — Milestones and context recovery

Read this first after any context loss. Design lives in ARCHITECTURE.md; do not redesign approved parts.

## Hard deadline
Submission closes **Sun 20 Dec 2026, 9:00 PM IST = 15:30 UTC = 10:30 AM EST**. Entry closed 15 Dec (owner must already be entered). At M0 completion (19 Dec ~21:30 UTC) about **18 h** remain.

## Status
| M | Name | Status | Time box (UTC) |
|---|---|---|---|
| 0 | Architecture, datasets, feasibility | COMPLETE (approved) | 21:05–21:40, 19 Dec |
| 1 | Secure foundation + audio (+ TensorTonic env check) | COMPLETE (TensorTonic env check still open, needs owner) | 1.5 h |
| 2 | Gradium STT/TTS integration + live smoke test | COMPLETE: live smoke test passed 2026-12-19 21:4x UTC | 1.5 h |
| 3 | AASIST-L + D1/D2 data + preliminary acoustic eval | COMPLETE — detector runs, but not usable on Gradium TTS (AUC≈chance) | done 22:20 UTC |
| 4 | Semantic engine + fusion + D3 | COMPLETE — test 3-class acc 0.875 | done 22:50 UTC |
| 5 | Voice defence + end-to-end demo (offline/live/custom) | COMPLETE — 8 scenarios live + cached, 24/24 guidance verified, offline replay identical | done 22:20 UTC |
| 6 | Evaluation, findings, security tests (owner listens) | COMPLETE (owner listening checks pending) | done ~23:00 UTC |
| 7 | Notebook packaging, upload, Save & Run All on TensorTonic | COMPLETE locally — notebook built and verified 14/14; upload, Run All and Submit are owner steps (HUMAN_ACTION_REQUIRED.md) | done ~00:15 UTC 20 Dec |
| 8 | Optional enhancements | COMPLETE (portability checks only, no feature changes): notebook re-run in a clean kernel with torch blocked → 0 errors, acoustic UNAVAILABLE, 8/8 decisions match live; all src modules parse as Python 3.9/3.10 | done 20 Dec |
| 9 | Trained AI-voice detector + upload-first web dashboard (owner request) | COMPLETE: FraudVoice-CNN held-out AUC 0.999 (unseen speakers + Gradium voices), new result card in notebook and `app/server.py`; 176 tests pass; notebook 14/14, no-torch run 0 errors | done 20 Dec |
| 10 | Blind automated end-to-end test (owner request, no human input) | COMPLETE: 34 clips (Gradium, Windows voices, held-out humans); English scam calls 8/8 flagged (7 'Likely a scam'), harmless 0/20 flagged, vague 4/4 'Not enough to judge'; Spanish scam missed (English-only); detector AUC 0.991 Gradium vs human, 0.906 Windows vs human; 2,899 of 3,000 approved credits (balance ≈70,103); notebook §7b, 14/14 checks, 5 charts | done 20 Dec |

Sum ≈ 14.5 h work + approval waits, ending ~12:00 UTC at best: **~3.5 h buffer if approvals are prompt**. Approvals overnight are the main schedule risk. Fallback plan if behind at 09:00 UTC: freeze features, go straight to M7 with whatever has passed its tests, and document the rest as limitations.

## Credit plan (Gradium: TTS 1 credit/char, STT 2 credits/s)

**Actual allocation is 120,000 credits (provider, 2026-12-19), not 145,000.** Used so far: **36,600** (M2 smoke 272 + M3 synthetic set 5,051 + M5 demo 7,955 + M6 STT 732 / ablation 4,207 / kit 18,219, estimates); **provider balance 83,400** after M6 (authoritative). Owner-requested live re-run of scenario 4 on 20 Dec (STT XS2vJ3J3vMA, TTS JQVihSyf3hQ, HIGH_RISK F2, guidance VERIFIED, results not cached): 323 credits → **provider balance 83,077**. Control check the same day (live pytest, notebook LIVE scenario, LIVE custom with consent): 494 credits → **provider balance 82,583**. AI-voice detector + upload dashboard (owner-approved up to 10,000): 241 training clips 8,860 + 3 new guidance clips 629 + 2 live app upload tests 92 = 9,581 credits → **provider balance ≈ 73,002**. Reserve of 67,000 untouched.
| Purpose | Planned | Basis |
|---|---:|---|
| Smoke test (M2) | 1,000 | 2 TTS + 2 STT calls |
| Synthetic eval set D2 (M3) | 10,000 | ~40 clips × ~200 chars + STT |
| Demo scenarios + guidance (M5) | 10,000 | 8 scripts + 3 guidance variants each |
| TTS findings, kit passages orig vs normalised + round-trip STT (M6) | 25,000 | 30 × ~300 chars × 2 + ~2.5k STT |
| STT WER on LibriSpeech subset (M6) | 2,000 | ~40 × 10 s × 2 |
| Final live validation (M7) | 5,000 | one live end-to-end run |
| Reserve (never touched automatically) | 67,000 | |
| **Total** | **120,000** | estimates only; authoritative balance via `gradium.usages.get` |

## Final acceptance criteria (M7 gate)
1. Notebook opens on TensorTonic; **Save & Run All** completes in offline mode with no API key and zero network calls.
2. Live mode runs end-to-end when the owner sets the flag and key; results labelled LIVE.
3. All 8 scenarios render audio, transcript, acoustic, semantic, evidence, uncertainty, caution level, actions and spoken guidance — each labelled LIVE or CACHED.
4. Reported metrics match saved evaluation artefacts; sample counts shown; small sets called preliminary.
5. FINDINGS.md has ≥8 genuine Gradium findings with request IDs, reproduction steps and owner listening notes (or "pending").
6. Security criteria in THREAT_MODEL.md §5 pass; secret scan clean; no absolute paths; no custom data.
7. Unit tests pass locally; failures, if any, listed.
8. Demo script fits 3 minutes using only working features.

## Open questions for the owner
- Q1: Are you entered in the contest (entry closed 15 Dec)?
- Q2: In your TensorTonic notebook, run `import sys, platform; print(sys.version)`, `import torch` and `!pip --version` (or allow me to look via Chrome) — decides how AASIST-L ships.
- Q3: Can you record ≤6 short clips of yourself reading fictional scripts (for human-voice scenarios 3, 5, 6)? Without them those scenarios use LibriSpeech (benign only) and Scenario 3 is marked "not demonstrated with human audio".
- Q4: Given the deadline, may approvals cover two milestones at a time (M1+M2, M4+M5)?

## Decisions log
- 2026-12-19: AASIST-L chosen (MIT, weights in repo, CPU-friendly). Kaggle not used; LibriSpeech partial download + Gradium-generated synthetic set + project-written intent set. WAV-only input. No speaker comparison in MVP.

- 2026-12-19: M1+M2 approved together (owner: pair milestones). WAV decoder written in numpy (no soundfile/libsndfile). Gradium SDK checked from source: `client.tts(setup=dict, text=)` -> TTSResult(raw_data, sample_rate, request_id, text_with_timestamps); `client.stt(setup, np.int16 array, sample_rate=24000)` -> STTResult(text, text_with_timestamps, request_id); `client.voice_list()`, `client.credits()`. SDK raises plain `Exception` with WS close codes in the text, so `security.classify_exception` maps by status/code/text. SDK has no WS timeout: we wrap each call in `asyncio.wait_for`.

- 2026-12-19 M2 live: catalog voices need `voice_get(include_catalog=True)` (voice_list() = custom only). Gradium TTS WAV uses 0xFFFFFFFF streaming sizes; decoder accepts that marker. Findings F-001..F-004 in docs/FINDINGS.md.

- 2026-12-19 M3: LibriSpeech via HTTP range (first 60 MB) -> 40 utts / 8 speakers; Gradium paired set 40 clips / 8 voices. Pre-registered rule: usable iff dev AUC >= 0.70. AASIST-L dev 0.633 -> unusable -> UNCERTAIN always. Full AASIST dev 0.533.
- 2026-12-19 M5: pipeline with per-stage isolation; guidance is template-only (no transcript text spoken); bounded reliability loop (1 regeneration, then written fallback). Scenario 3 uses a labelled synthetic stand-in (no owner recordings). First run caught a template bug (simple/insufficient lacked its critical phrase) -> fixed + test; s5/s6 regenerated.
- 2026-12-19 M6: STT WER, kit normalisation and ablation run live; robustness local. Ablation: oracle synthetic-detector FPR 0.545 vs fused 0.023; AASIST adds nothing. Fusion rules NOT changed after seeing results.
- 2026-12-19 M7 (autonomous policy): self-contained notebook (%%writefile modules + embedded asset zip), offline by default, verified by scripts/verify_submission.py. Decisions D-09..D-12 in DECISIONS.md.
- 2026-12-19 M4: rules tuned on dev only; frozen (hashes in artifacts/evaluation/semantic_rules_frozen.sha256) before the single test run. Do NOT tune on test results. Fusion changes vs original table: F6b (vague message -> INSUFFICIENT_EVIDENCE), F7 only for identity claim without safety advice; LOW otherwise -> LOW_RISK.

## Context-recovery notes
- Project root: `Claude Work/fraudvoice/`. Python on this machine: `py` (3.12.7). torch 2.16.0+cpu installed in .venv.
- Gradium SDK is async (`await client.tts(...)`, `client.stt_stream(...)`); key env var `GRADIUM_API_KEY`; WS close 1008 = auth/limit, never retry.
- AASIST score = `out[:,1]` bona-fide logit, 16 kHz, 64,600-sample windows, tile-pad short clips.
