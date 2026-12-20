# FraudVoice AI — Model card (M3/M4, 2026-12-19)

## 1. Acoustic authenticity: AASIST-L
| Item | Value |
|---|---|
| Source | github.com/clovaai/aasist, `models/weights/AASIST-L.pth` (MIT, © 2021 NAVER Corp.) |
| SHA-256 | `814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a` (pinned; any other file is refused) |
| Parameters | 85,306 (matches the paper/README) |
| Loading | `torch.load(..., weights_only=True)`, `strict=True`; official `main.py` not used |
| Input | mono 16 kHz float, 64,600-sample windows (4.04 s), 50 % hop, short clips tiled like the official `pad()` |
| Output used | bona-fide logit `out[:,1]` per window; clip score = median. **Uncalibrated, not a probability.** |
| Training data | ASVspoof 2019 LA (VCTK speakers, 2019-era TTS/VC attacks) |
| Runtime | PyTorch 2.16.0 CPU, 4 threads: **277 ms per window** mean (80 clips, 284 windows) |

### Measured on modern TTS (preliminary, n = 80)
Bona fide = 40 LibriSpeech test-clean utterances (8 speakers); spoof = 40 Gradium TTS clips of the **same sentences** (8 catalog voices). Dev/test split by speaker and by voice.

| Split | ROC-AUC | EER | Notes |
|---|---:|---:|---|
| dev (20 v 20) | 0.633 | 0.35 | below the pre-registered usability bar (0.70) |
| test (20 v 20) | 0.428 (95 % bootstrap CI 0.25–0.62) | 0.55 (oracle, diagnostic) | indistinguishable from chance |

Full AASIST (297,866 params, same repo, SHA-256 `51d2d9cf…`) was checked on **dev only**: ROC-AUC 0.533 → not tested further.

**Decision (pre-registered rule):** thresholds marked `usable: false`; the detector still runs and reports its score, but every clip is classified `UNCERTAIN` and the result is `DEGRADED`. It never contributes `LIKELY_SYNTHETIC` to fusion.

**Interpretation:** a 2019-trained anti-spoofing model does not recognise Gradium's 2026 TTS as synthetic. Detecting the voice is not a reliable defence on its own; that is why FraudVoice's risk decision is driven by what is said.

Limitations: small n; LibriSpeech is read audiobook speech (not phone calls); one TTS vendor; resampling 48→16 kHz applied to the synthetic clips only (human clips are natively 16 kHz) — a possible confound, which would if anything make spoofs *easier* to spot.

## 2. Semantic fraud intelligence: rule baseline (`src/semantic.py`)
Transparent regular-expression lexicon in 10 categories (financial request, credential request, remote access, urgency, secrecy, threat, verification bypass, impersonation, redirection, instruction injection), with negation, educational/reported-speech framing, safety-advice and ambiguity detection. No ML model, no LLM.

Risk: HIGH = request + pressure; MEDIUM = credential/remote-access request alone or ≥2 pressure categories; LOW = one category; NONE.

### Measured (intent set D3, text only, through fusion)
| Split | n | 3-class acc. | Suspicious precision | recall | FPR |
|---|---:|---:|---:|---:|---:|
| dev (rules tuned here) | 40 | 1.00 | 1.00 | 1.00 | 0.00 |
| **test (frozen rules, run once)** | 40 | **0.875** | **0.938** | **0.938** | **0.042** |

Rules frozen before the test run: `artifacts/evaluation/semantic_rules_frozen.sha256`.

Test failures (kept, not fixed): missed utility-shutoff threat paid by "prepaid card" (vocabulary gap); bank safety notice flagged as remote-access request ("open your banking app"); 3 of 8 vague messages read as low risk.

Limitations: the same author wrote the rules and the test texts, so results likely overstate real-world performance; English only; short single-speaker texts, not real calls; depends on STT accuracy.

## 3. Fusion (`src/fusion.py`)
Deterministic first-match policy (ARCHITECTURE §7), with rule IDs in every result. Tested properties: synthetic + legitimate → LOW_RISK; suspicious human → HIGH_RISK; missing transcript never → LOW_RISK; poor audio without strong signals → INSUFFICIENT_EVIDENCE.

## 4. End-to-end ablation (M6, LIVE audio)
60 clips (40 intent-test texts via Gradium TTS + 20 human LibriSpeech), target suspicious vs rest: acoustic-only F1 0.000; oracle authenticity F1 0.571 with FPR 0.545; semantic on Gradium STT F1 0.903; full fusion F1 0.938, FPR 0.023. Details: EVALUATION.md §5.

## 5. Voice defence (M5)
Guidance text comes only from templates keyed by caution level, evidence categories and authenticity — never from the transcript. Normaliser: numbers, money, percentages, times, ISO dates, ordinals, units, IDs (digit by digit), ZIP codes, common abbreviations. Verification: round-trip Gradium STT, critical phrases need ≥80 % in-order word coverage; one regeneration with phrase rewrites; otherwise the audio is withheld and written guidance shown.

## 6. Robustness of the acoustic model (M6, LOCAL)
White noise at 20/10/0 dB, telephone μ-law and 2-s clips: AUC 0.215–0.5425, never useful. Gradium STT on the same kind of degradation stays at ≈3 % WER (EVALUATION.md §2–3).
