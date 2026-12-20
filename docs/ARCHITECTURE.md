# FraudVoice AI — Architecture (Milestone 0)

> Trust the conversation, not just the voice.

Status: **design, approved items only**. Nothing in this file claims a component works; each milestone report records what was actually tested.

## 1. Verified facts this design rests on (checked 2026-12-19)

| Fact | Source | Effect on design |
|---|---|---|
| Submissions close **20 Dec 2026, 9:00 PM IST = 15:30 UTC = 10:30 EST** | tensortonic.com contest overview | ~18 h left at M0 time. Scope is cut hard (see §3). |
| New entries closed **15 Dec 2026** | same | Owner must already be entered. **Blocker if not.** |
| Submission = a saved version of the hosted TensorTonic notebook ("Save Version → Save & Run All", then "Submit project") | same | Final artefact is a notebook that runs top to bottom on TensorTonic, not a repo. |
| Voice "findings" go in the notebook's **Findings tab** and are part of evaluation; starter `speak()` prints a **session ID** needed per finding | starter page | Every Gradium call logs its `request_id`; FINDINGS.md carries it. |
| Kit files: `public-sample.jsonl` (30 records `{id, kind, text}`), `conversation-sample.jsonl` (3 records `{id, scenario, turns[{role, text, interrupt_after_ms?}]}`) | kit page + file fetch | TTS evaluation reads these exact fields. |
| Judging weights (30/30/20/15/5) | owner's brief only; Evaluation tab was not retrievable without login | Treated as given; owner to confirm in the notebook UI. |
| Gradium SDK `gradium` 0.6.5, MIT, Python ≥3.10, deps `aiohttp`, `numpy`; env var `GRADIUM_API_KEY`; async API | gradium-py repo, docs | `gradium_client.py` wraps async calls; notebook uses top-level `await`. |
| TTS: `client.tts(setup={voice_id, output_format}, text)` → `raw_data, sample_rate, request_id`; WAV = 48 kHz 16-bit mono; **1 credit / character** | docs | Guidance capped at 600 chars → ≤600 credits per spoken answer. |
| STT: `client.stt_stream(setup, audio_iter)` / `stt_realtime(...)`, input `pcm_16000`/`pcm_24000`/`wav`, word timestamps (`start_s`, `stop_s`), VAD; **2 credits / second** | docs | STT gets a 24 kHz mono PCM16 copy; 120 s max clip ⇒ ≤240 credits. |
| Concurrency limit (free plan) TTS 2 / STT 3; WS close 1008 = bad key / over limit | docs limits, errors | Max 1 in-flight request; 1008 is never retried. |
| Credit balance call: `await gradium.usages.get(client)` | docs credits page | Live mode reads the real balance before spending. |
| AASIST / AASIST-L (clovaai/aasist): **MIT**, weights in repo (`models/weights/AASIST-L.pth`, 85,306 params), trained on ASVspoof 2019 LA; raw 16 kHz waveform, 64,600 samples (~4.04 s), eval pads by tiling; score = `out[:,1]` = **bona-fide logit**, uncalibrated; reported EER 0.99 % on LA eval (in-domain) | repo README, configs, `main.py`, `data_utils.py` | Acoustic engine = AASIST-L (see §6). |

Not yet verified (needs the owner's logged-in notebook): Python version, whether `torch` is preinstalled or `pip install` and internet work, GPU, Files-tab upload limits, `ipywidgets` support. These decide the packaging route in §8 and are the first task of M1.

## 2. Local environment (measured)

Windows 11, Python 3.12.7 (`py`), 31.3 GB RAM, 10 logical CPUs, RTX 5070 Laptop 8 GB, 145 GB free disk. Installed: `numpy` only (no torch, scipy, soundfile, jupyter). TensorTonic hardware is assumed to be **CPU-only** until proven otherwise; every mandatory path must run on CPU.

## 3. Scope

### Mandatory MVP (ships in the notebook)
1. Security gateway: secret access, consent flags, WAV-only validation, limits, temp cleanup, redaction, HTML escaping, credit budget.
2. Audio ingestion: decode WAV, mono, resample to 16 kHz (acoustic) and 24 kHz (Gradium STT), quality checks (silence, clipping, duration, level), 4.04 s windows with timestamps.
3. Acoustic authenticity: AASIST-L, genuine inference, segment aggregation, three-way output (`LIKELY_BONAFIDE` / `LIKELY_SYNTHETIC` / `UNCERTAIN`), threshold fitted on a dev split only.
4. Gradium STT with word timestamps.
5. Semantic engine: transparent rule baseline with negation, reported-speech / educational context, benign counter-patterns, evidence with timestamps.
6. Deterministic fusion → `LOW_RISK | CAUTION | HIGH_RISK | INSUFFICIENT_EVIDENCE | ANALYSIS_UNAVAILABLE`.
7. Explainability built only from evidence items.
8. Gradium voice defence: templated spoken guidance (short + detailed + simple), 5 fixed follow-up questions.
9. Voice reliability: text normaliser before TTS, one round-trip STT check of critical phrases, max **one** regeneration, written fallback.
10. Offline mode (default Run All) on cached, labelled real artefacts; live mode behind an explicit flag; custom WAV mode behind consent flags.
11. Evaluation: acoustic (small, preliminary), semantic, ablation on a shared target, STT WER, TTS original-vs-normalised on kit passages, security tests.
12. FINDINGS.md with Gradium request IDs.

### Optional (only if time remains after M7 passes)
Speaker comparison (ECAPA), ipywidgets UI, streaming input, extra languages, a trained text classifier, MP3/FLAC input, calibration beyond a single threshold.

### Explicitly out
Training any neural net, Kaggle-scale downloads, LLMs, Docker, remote hosting, telephony.

## 4. Module map (layer → file)

| Layer | File | Responsibility (short) |
|---|---|---|
| 1 Presentation | `src/demo.py` | HTML dashboard (escaped), waveform plot from real samples, audio players, status chips |
| 2 Gateway | `src/security.py`, `src/config.py` | secrets, consent, limits, redaction, budget, audit events, temp dirs |
| 3 Ingestion | `src/audio.py` | WAV signature check, bounded decode, resample, quality, windows |
| 4 Acoustic | `src/acoustic.py` (+ vendored `src/aasist_model.py`, MIT header kept) | AASIST-L load (`weights_only=True`), inference, aggregation |
| 5 STT | `src/gradium_client.py` | the only module that talks to the network |
| 6 Semantic | `src/semantic.py` | rules, context, evidence |
| 8 Fusion | `src/fusion.py` | policy table §7 |
| 9 Explain | `src/explainability.py` | summary, reasons, redacted excerpts |
| 10 Voice defence | `src/voice_defense.py` | templates, follow-up Q&A |
| 11 Reliability | `src/voice_reliability.py` | normaliser, round-trip check |
| 12 Eval | `src/evaluation.py` | metrics (EER, ROC-AUC, WER, confusion) with numpy only |
| — | `src/contracts.py` | dataclasses + enums below |
| — | `src/text_metrics.py` | word normalisation, WER (added M2) |
| — | `src/pipeline.py` | orchestration, per-stage failure isolation |
| 7 Speaker | `src/identity.py` | **not created** unless optional work is approved |

`gradium_client.py` is the single network egress point; `pipeline.py` refuses to call it without a `ConsentRecord` that permits the audio's source type.

## 5. Data contracts (`src/contracts.py`)

All dataclasses are `frozen=True`; enums are `str` enums so they serialise to JSON.

```text
Status            = AVAILABLE | UNAVAILABLE | FAILED | DEGRADED | INSUFFICIENT_EVIDENCE
SourceType        = DEMO_CACHED | DEMO_LIVE | CUSTOM | EVALUATION
ResultOrigin      = LIVE | CACHED | MOCK          # printed on every card
QualityStatus     = GOOD | FAIR | POOR | UNUSABLE
Authenticity      = LIKELY_BONAFIDE | LIKELY_SYNTHETIC | UNCERTAIN | UNAVAILABLE
SemanticRisk      = NONE | LOW | MEDIUM | HIGH | UNAVAILABLE
CautionLevel      = LOW_RISK | CAUTION | HIGH_RISK | INSUFFICIENT_EVIDENCE | ANALYSIS_UNAVAILABLE
Severity          = INFO | LOW | MEDIUM | HIGH

AudioMetadata     audio_id, source_type, duration_seconds, sample_rate, channels, file_size,
                  detected_format, clipping_ratio, silence_ratio, rms_dbfs, quality_status, quality_notes[]
TranscriptResult  status, transcript, segments[(text, start_s, end_s)], language, provider,
                  request_id, origin, latency_ms, estimated_credits, limitations[], error_code
DetectorResult    detector_name, detector_version, status, score (float|None), score_type
                  ("uncalibrated_bonafide_logit"), classification (Authenticity), segment_scores[],
                  evidence[], quality, limitations[], latency_ms, origin
EvidenceItem      evidence_id, source_component, category, severity, redacted_description,
                  timestamp_start, timestamp_end, supporting_context (redacted), limitations[]
RiskAssessment    analysis_id, authenticity_status, semantic_risk, caution_level, confidence_status,
                  evidence_items[], available_detectors[], unavailable_detectors[], limitations[],
                  recommended_actions[], policy_rule_id
VoiceResponse     sanitized_text, normalized_text, audio_ref, voice_id, generation_status,
                  verification_status, request_id, origin, latency_ms, estimated_credits, error_code
AuditEvent        event_id, timestamp, component, stage, status, duration_ms, estimated_credits,
                  error_category                      # never text, audio, keys or embeddings
ConsentRecord     allow_external_stt, allow_external_tts, source_type, granted_at   # in memory only
```

Validation: scores must be finite; ratios in [0,1]; timestamps `0 ≤ start ≤ end ≤ duration`; text fields length-capped.

## 6. Acoustic model decision

**Chosen: AASIST-L** (clovaai/aasist, MIT, NAVER Corp.).

Why: official repo ships the weights; 85 k parameters ⇒ CPU inference in milliseconds per 4 s window; raw-waveform input means no feature pipeline to get wrong; peer-reviewed (ICASSP 2022). AASIST (full) is kept as a drop-in alternative if CPU time allows; RawNet2 and wav2vec2 classifiers were rejected for size (wav2vec2 ~300 M params) or for lacking an official licensed checkpoint.

How it is used honestly:
- Input: mono, 16 kHz, float32 in [-1,1], windows of 64,600 samples, 50 % hop; clips < 64,600 samples are tiled exactly like the official `pad()`.
- Output: per-window bona-fide logit `out[:,1]`; clip score = median of windows; score shown as "uncalibrated logit, higher = more bona fide", never as a probability.
- Decision: two thresholds fitted on the **dev** split only, giving an `UNCERTAIN` band.
- Loading: `torch.load(path, map_location="cpu", weights_only=True)`, SHA-256 recorded; the repo's `main.py` is not used (it raises on CPU).
- Known limits written into MODEL_CARD.md: trained on 2019-era VCTK-based attacks; modern TTS such as Gradium is an **unseen generator**, so real-world detection may be poor — that is a finding to measure, not hide.

If `torch` cannot run on TensorTonic (checked first thing in M1): ship the acoustic stage as **UNAVAILABLE in the hosted run** plus clearly labelled `CACHED` scores computed locally with the same code, or export AASIST-L to ONNX if `onnxruntime` is present. No heuristic stand-in.

## 7. Fusion policy (deterministic, first match wins)

| ID | Condition | Caution |
|---|---|---|
| F0 | STT failed **and** acoustic unavailable | ANALYSIS_UNAVAILABLE |
| F1 | Quality UNUSABLE, or transcript empty / < 3 words | INSUFFICIENT_EVIDENCE |
| F2 | Semantic HIGH (a sensitive/financial request **plus** ≥1 pressure, secrecy, impersonation or verification-bypass indicator, direct, not negated, not educational/reported) | HIGH_RISK (any authenticity) |
| F3 | Semantic MEDIUM and authenticity LIKELY_SYNTHETIC | HIGH_RISK |
| F4 | Semantic MEDIUM (any other authenticity) | CAUTION |
| F5 | Semantic UNAVAILABLE (acoustic alone never decides fraud) | INSUFFICIENT_EVIDENCE |
| F6 | Quality POOR with semantic LOW/NONE | INSUFFICIENT_EVIDENCE |
| F6b | No direct indicator and the message is vague (≥2 ambiguity markers, or 1 in <10 words) or very short | INSUFFICIENT_EVIDENCE |
| F7 | Semantic LOW whose only signal is an identity claim, and no safety advice present | CAUTION |
| F8 | Everything else (NONE, or a single non-identity indicator such as benign urgency); synthetic ⇒ informational note only | LOW_RISK |

Confidence status is lowered one step for each unavailable detector and for POOR quality. Every assessment stores `policy_rule_id` so the explanation can say exactly why.

## 8. Notebook packaging

TensorTonic runs a hosted notebook; sibling `.py` files are not guaranteed. Plan: develop in `src/`, then `scripts/build_notebook.py` concatenates modules into ordered code cells (no absolute paths), appends cached demo artefacts as small files in the Files tab if uploads work, else as base64 inside a cell (budget: AASIST-L weights + ≤8 demo clips at 16 kHz mono ≈ < 3 MB). The notebook installs nothing it does not need; `gradium` is imported lazily so offline Run All works without it.

Event loop: notebooks already run one, so client calls use top-level `await`; scripts use `asyncio.run`.

## 9. Dependency plan (to pin after the M1 environment check)

| Package | Why | Mandatory |
|---|---|---|
| numpy | everything | yes |
| scipy | `resample_poly`, WAV I/O fallback | yes |
| ~~soundfile~~ | dropped in M1: WAV decoder written in numpy (`src/audio.py`), so no native codec library | — |
| torch (CPU) | AASIST-L | yes for acoustic stage |
| gradium==0.6.5 | STT/TTS | live mode only |
| matplotlib | waveform, confusion matrix | yes |
| pytest | tests (dev only) | dev |
| nbformat | build notebook (dev only) | dev |

No librosa, transformers, speechbrain, rapidfuzz or num2words: WER and number-to-words are small enough to write and test ourselves.

## 10. Resource estimates

Disk: AASIST-L weights < 1 MB; LibriSpeech subset ≤ ~50 MB extracted (partial download, see DATASET_MANIFEST); demo/eval audio ≤ 30 MB. RAM: < 1.5 GB including torch. CPU: AASIST-L ≈ tens of ms per window (to be measured). Gradium credits planned ≤ 60 k of 145 k (MILESTONES.md §Credits).

## 11. Project structure

As in the brief, minus `src/identity.py` and `tests/test_identity.py` (optional), plus `src/aasist_model.py` (vendored MIT model definition) and `data/manifests/datasets.json`. Files are created in the milestone that needs them; no empty modules.
