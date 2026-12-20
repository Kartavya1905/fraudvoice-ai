# FraudVoice AI — Evaluation (M3, M4, M6)

All numbers below come from scripts in `scripts/` and the JSON files in `artifacts/evaluation/`. Nothing is estimated or copied from papers. Sample sizes are small, so every result is **preliminary**; where a confidence interval was computed it is shown.

Origin labels: **LIVE** = measured with real Gradium calls on 2026-12-19 (request IDs stored per item); **LOCAL** = computed offline on this machine.

## 1. Datasets used
See `DATASET_MANIFEST.md`. Test split only unless stated: 20 LibriSpeech human clips (4 speakers), 20 Gradium TTS clips (4 voices unseen in dev), 40 intent texts (16 suspicious / 16 legit / 8 ambiguous), the contest kit (30 passages + 3 conversations). Rules and thresholds were fitted on dev and frozen before test was scored (`semantic_rules_frozen.sha256`).

## 2. Acoustic authenticity — AASIST-L (LOCAL)
| Split | AUC (human positive) | EER | Note |
|---|---|---|---|
| dev (20 + 20) | 0.6325 | 0.35 | threshold 0.0374 fitted here |
| test (20 + 20) | **0.4275** (95 % CI 0.247–0.615) | 0.55 (oracle) | below chance; all 40 test clips → UNCERTAIN |

Full AASIST on dev: AUC 0.5325 (test not scored). Pre-registered rule "usable only if dev AUC ≥ 0.70" failed, so the detector ships with `usable: false` and every result is UNCERTAIN, never LIKELY_SYNTHETIC. Gradium TTS scores *more* human-like than real humans on average (test mean logit +0.147 vs −0.227). Inference 276.6 ms per 4 s window on CPU.

### Robustness (LOCAL, `robustness_eval.json`, test 20 + 20)
| Condition | Quality gate (GOOD/FAIR/POOR) | AUC | mean logit human / Gradium |
|---|---|---|---|
| clean | 39 / 1 / 0 | 0.4275 | −0.23 / +0.15 |
| white noise 20 dB | 38 / 2 / 0 | 0.215 | −0.75 / +0.55 |
| white noise 10 dB | 0 / 40 / 0 | 0.2875 | −2.27 / −1.85 |
| white noise 0 dB | 0 / 0 / 40 | 0.300 | −3.51 / −3.31 |
| telephone (8 kHz μ-law) | 39 / 1 / 0 | 0.5425 | −1.24 / −1.41 |
| first 2 s only | 27 / 9 / 4 | 0.5075 | −0.94 / −1.38 |

Reading: no condition gives useful separation; noise pushes all scores towards "spoof". This is why fusion never lets the acoustic score raise or lower risk on its own. (The clean row reproduces the M3 test AUC exactly — an independent check of the scoring code.)

## 3. Gradium STT accuracy (LIVE, `gradium_stt_eval.json`)
LibriSpeech test split, 20 utterances, true transcripts from the corpus. WER after lower-casing and punctuation removal; no spelling normalisation (so "Mr." vs "MISTER", "colored" vs "COLOURED" count as errors).

| Condition | Corpus WER | Mean WER | Completed | Mean latency | Real-time factor |
|---|---|---|---|---|---|
| clean | **3.06 %** | 2.76 % | 20/20 | 2,479 ms | 0.28 |
| + white noise 10 dB SNR | **2.63 %** | 2.55 % | 20/20 | 2,475 ms | 0.28 |

Worst item: `3575-170457-0005` (requests `BRhCQaLoTFQ`, `Tbg8lYe8F0Y`), WER 0.143 in both conditions: "a Tory and" → "a Torian", "dissent" → "descent" — rare words, identical in clean and noisy audio. Credits: 732.

Extra data point (demo scenario s5, 0 dB SNR + clipping, human): WER 0.043 (`PuYB0sd5pB0`). Gradium STT is far more noise-robust than the acoustic model (FINDINGS F-008).

## 4. Semantic intent analysis (LOCAL on written text)
| Split | 3-class accuracy | Suspicious precision | Recall | FPR |
|---|---|---|---|---|
| dev (tuned on) | 1.000 | 1.000 | 1.000 | 0.000 |
| test (frozen, scored once) | **0.875** | 0.9375 | 0.9375 | 0.0417 |

Test errors: test-14 (utility shut-off + prepaid card → missed: "prepaid card" not a payment cue), test-19 (bank *safety* notice → flagged REMOTE_ACCESS, a false alarm), test-36/37/40 (vague → legit instead of ambiguous). Dev was tuned to 1.0, so the test figure is the honest one. The set was written by the author and is small; real scam calls are messier.

## 5. Ablation — does each part help? (LIVE audio pipeline, `gradium_ablation_eval.json`)
Target: **suspicious (1) vs legit/ambiguous (0)**. 60 clips: the 40 intent test texts spoken by the 4 test voices via Gradium TTS, plus the 20 LibriSpeech test clips (human, legit). Every clip went through the real pipeline: audio → AASIST-L → Gradium STT → semantic → fusion.

| System | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| A — acoustic only (AASIST-L says synthetic) | 0.733 | 0.000 | 0.000 | 0.000 | 0.000 |
| A* — oracle "is the voice synthetic?" | 0.600 | 0.400 | 1.000 | 0.571 | **0.545** |
| B — semantic on Gradium STT transcript | 0.950 | 0.933 | 0.875 | 0.903 | 0.023 |
| B_ref — semantic on the true text | 0.950 | 0.933 | 0.875 | 0.903 | 0.023 |
| C — full fusion policy | **0.967** | 0.938 | 0.938 | **0.938** | 0.023 |

What this shows:
1. **Authenticity is not intent.** Even a *perfect* synthetic-voice detector (A*) would flag 24 of 44 legitimate messages (55 % FPR), because honest services also use synthetic voices. This is the core design claim, measured.
2. **AASIST-L adds nothing here** (A: every clip UNCERTAIN). Reported, not hidden.
3. **Gradium STT costs nothing downstream on this set**: B on STT transcripts = B on reference text. Mean STT WER on these clips 1.8 % (synthetic) / 2.6 % (human). One STT error touched a key word: test-15 "wire five thousand dollars" → "why are $5,000" (STT `HVDNeTDhvQA`), lowering semantic risk HIGH → MEDIUM but still flagged (FINDINGS F-009).
4. **C's gain over B comes from the policy rule F7** (identity claim without safety advice → CAUTION; test-09, "it's your granddaughter… bail"), not from voice evidence. Remaining errors are the same as §4: test-14 missed, test-19 false alarm.

Fused distribution: HIGH_RISK 11, CAUTION 5, LOW_RISK 39, INSUFFICIENT_EVIDENCE 5. Credits 4,207; wall time 216 s.

## 6. Voice defence — spoken guidance reliability (LIVE)
8 demo scenarios × 3 modes = 24 guidance clips, each normalised, spoken by Gradium TTS, transcribed back by Gradium STT and checked for its critical phrases: **24/24 verified on first attempt** in the final run; TTS latency mean 2,616 ms (858–7,756). One template bug (simple / insufficient-evidence) was caught by this loop in the first run and fixed (FINDINGS F-007). Offline replay of all 24 from cache: decisions identical to the live run, 0 network attempts (`scripts/verify_offline_demo.py`).

## 7. Contest kit — text normalisation for TTS (LIVE)
Contest kit: 30 passages (11 kinds) + 3 conversations split into 10 turns = 40 texts. Each was spoken by Gradium TTS (voice Owen) twice — **original** text and **normalised** text (`normalize_for_speech`, normaliser v1) — then transcribed by Gradium STT. Where normalisation changed nothing (11 texts), the original result is reused. Metric: *canonical* WER, i.e. both reference and transcript are mapped to spoken words first, so "$12.49" and "twelve dollars and forty-nine cents" match; plus *critical-token preservation* (numbers, amounts, codes, capitalised names: is each one recoverable from the transcript?). Single run per condition: TTS is not deterministic (F-003) and run-to-run variance was not measured, so small differences are noise. Credits 18,219; wall time 751 s. Request IDs per item in `gradium_kit_eval.json`.

| Condition | Mean canonical WER | Critical tokens preserved | TTS success |
|---|---|---|---|
| original | 0.328 | 242 / 347 (69.7 %) | 40/40 |
| normalised (v1) | **0.308** | **256 / 347 (73.8 %)** | 40/40 |

By kind (mean canonical WER, original → normalised): numbers 0.399 → **0.219**; invoice 0.161 → 0.113; booking 0.262 → 0.206; code 0.728 → 0.642; conversation 0.139 → 0.136; names 0.524 (unchanged text); long-form 0.031 → 0.040; prescription 0.271 → 0.331; abbreviations 0.270 → 0.320; mixed 0.312 → 0.354.

Clearest case, `num-003` (finance figures): canonical WER 0.560 → 0.160 and tokens 6/13 → 11/13 (TTS `ut61UnlCGds` → `YeeMWNdVnUc`). Reading the outputs shows **Gradium already speaks many raw numerals well** ("$1.84B" was heard as "$1.84 billion"), so normalising mostly helps with symbols and compact notation ("YoY", ranges, "$0.93" → "93 cents").

**Defects found in normaliser v1 by this run** (fixed afterwards, regression tests added, *not* re-measured): "$1.84B" → "one dollar.84B"; "1,019.4M" half-converted; "11/19" → "eleven/nineteen"; IDs such as "4X7-882-19" mangled; "vs." left a stray full stop; trailing commas swallowed. Those defects explain the regressions on *mixed* and *prescription*. A re-run of the fixed normaliser on the same kit would be tuned on the evaluation data and is therefore not reported as a held-out result.

Canonical WER stays high for code, papers and names because round-trip STT cannot restore symbols, capitalisation or rare surnames (e.g. "Okonkwo-Hernández" → "Oconqua Hernandez"); those need human listening, not WER.

## 8. Security and privacy tests (LOCAL)
`pytest`: 168 passed, 1 skipped (the live test, skipped by default). Privacy tests cover: prompt injection in audio never reaching spoken output; audit events free of transcript text and secrets; redacted evidence; custom audio never written to disk or cache; consent required before any custom upload; HTML escaping of transcripts. Secret scan of all project files (excluding `.env`, `.venv`): no key-like strings.

## 9. Limitations
- Small, author-written intent set; dev tuned to 100 %; test 40 items.
- Human speech is read audiobook speech, not phone calls; synthetic speech is a single vendor.
- Round-trip STT checks consistency, not what a listener hears; **owner listening checks pending**.
- No owner recordings received, so Scenario 3 (human voice, suspicious) uses a labelled synthetic stand-in.
- Acoustic detector is not usable on modern TTS; a production system would need a detector trained on current generators.
