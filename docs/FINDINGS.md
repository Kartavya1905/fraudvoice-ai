# FraudVoice AI — Gradium findings (draft, started M2)

Genuine observations from live calls only. Each finding has the request ID needed by the TensorTonic Findings tab. Human listening notes are marked **pending** until the owner listens.

SDK `gradium==0.6.5`, Python 3.12.7, default TTS/STT models, output `wav`, STT input `pcm` at 24 kHz.

## F-001 — TTS WAV header carries streaming size markers (0xFFFFFFFF)
- Category: output format / integration
- Input: "This is the FraudVoice safety check. If a caller asks for money or a code, hang up and call back on a number you already trust." voice Owen (`first English catalog voice`), `output_format="wav"`
- Request IDs: `7Sd4KROfB8g` (2026-12-19 21:39 UTC), `v9xQ9woAh2I`
- Expected: a WAV whose RIFF and `data` sizes match the file (775,724 bytes).
- Actual: RIFF size and `data` size are both `4294967295` (0xFFFFFFFF); the PCM (48 kHz, 16-bit, mono) runs to end of file.
- Effect measured: Python `wave` reports `getnframes() = 2,147,483,647` (≈12.4 h) instead of 387,840 frames (8.08 s); `scipy.io.wavfile.read` succeeds but warns "Reached EOF prematurely"; a strict validator (ours, first version) rejected the file as truncated.
- Application fix: accept the exact 0xFFFFFFFF marker as "data to EOF", still enforcing size/duration limits (`src/audio.py`, test `test_streaming_wav_size_marker_accepted`).
- Reproduce: `scripts/live_smoke_test.py --authorize`, then inspect bytes 4–8 and 40–44 of the saved WAV.
- Remaining limitation: any downstream tool that trusts the header length can mis-measure duration.

## F-002 — Brand name "FraudVoice" comes back as "fraud voice" in round-trip STT
- Category: round-trip STT / compound names
- Input and voice as F-001. STT request ID `jdiVbhuZDuE`.
- Expected: "this is the FraudVoice safety check…"
- Actual: "this is the fraud voice safety check. If a caller asks for money or a code, hang up and call back on a number you already trust." — all other 25 words exact; WER 0.077 (1 substitution + 1 insertion over 26 words).
- Interpretation: may be TTS pronouncing two words or STT splitting an unknown compound; **listening check pending** to tell which.
- Possible correction: write "Fraud Voice" in spoken text, or normalise compounds before comparison. To evaluate in M6.

## F-003 — Same text + voice gives different audio length on repeat
- Category: reproducibility
- Requests `7Sd4KROfB8g` vs `v9xQ9woAh2I`, identical setup and text.
- Actual: 775,680 vs 791,040 PCM bytes (8.08 s vs 8.24 s).
- Consequence: generated demo audio must be cached (with hashes) for a reproducible offline notebook; regenerating gives different files.

## F-004 — `voice_list()` returns no catalog voices (developer experience)
- `client.voice_list()` returned `[]` for a new account; the 1,870 catalog voices need `client.voice_get(include_catalog=True)`. The starter's "first English voice" step relies on the catalog.

## F-005 — Gradium TTS is not detected by AASIST anti-spoofing models
- Category: synthetic-speech detectability (positive for Gradium naturalness, negative for voice-only defences)
- Input: 40 LibriSpeech test-clean sentences, sentence-cased, read by 8 catalog voices (dev: Owen, Laurel, Sterling, Lydia; test: Nora, Elliot, Tamsin, Archie). Request IDs per clip in `data/processed/gradium_synth/gradium_synth.csv`.
- Expected (if the detector generalised): synthetic clips score lower than the matching human recordings.
- Actual: AASIST-L ROC-AUC 0.633 (dev) / 0.428 (test, 95 % CI 0.25–0.62); full AASIST 0.533 (dev). No better than chance on test.
- Reproduce: `scripts/generate_synthetic_set.py --authorize` (≈5k credits; audio differs per run, see F-003) then `scripts/eval_acoustic.py`; cached scores in `artifacts/evaluation/acoustic_scores.csv`.
- Application response: acoustic result reported as UNCERTAIN/DEGRADED; risk decided by conversational evidence.

## F-006 — TTS latency for short sentences
- 40 requests, 7.8 s mean audio: mean 1,993 ms, min 1,059 ms, max 3,815 ms (buffered `client.tts`, wav, from Windows laptop, 2026-12-19 ~22:10 UTC). Single session, single network; not a benchmark.

## F-007 — Spoken safety guidance survives the Gradium round trip (24/24 verified)
- Category: voice defence / reliability loop (M5)
- Setup: 8 demo scenarios × 3 guidance modes (short, detailed, simple); text built only from templates, normalised (`src/voice_reliability.py`), spoken by catalog voice Owen, then transcribed by Gradium STT and checked for the level's critical phrases (e.g. "do not send money", "hang up", "a number you already trust"); ≥80 % in-order word coverage required, at most one regeneration.
- Result (final run): 24/24 `VERIFIED` on the first attempt; guidance length mean 164 chars (max 529); TTS latency mean 2,616 ms (min 858, max 7,756). Per-mode request IDs in `artifacts/approved_demo_results/scenario_s*_live_record.json`; e.g. s4 short guidance and its five spoken follow-up answers (`OoSHk5HwfOg`, `hvG5KnPexss`, `zP-UM6lkIAc`, `RUKoVnejgLY`, `mmcCus2Jalw`).
- Failure seen and fixed: in the first run, the *simple* template for INSUFFICIENT_EVIDENCE ("This is not clear enough to judge…") did not contain its own critical phrase, so scenarios s5 and s6 failed the check twice and the loop withheld the audio and showed written guidance (`FAILED_TEXT_FALLBACK`) — the bounded fallback working as designed, but caused by our template, not by Gradium. Template fixed; unit test `test_guidance_is_templated_short_and_digit_free` now enforces it; s5/s6 regenerated and verified.
- Limitation: round-trip STT is a consistency check, not proof of what a listener hears. **Owner listening check pending.**

## F-008 — Gradium STT stays accurate on audio our quality gate rejects
- Category: STT robustness vs. application policy (M5 demo)
- Input: LibriSpeech `1320-122612-0008` (human) with white noise at 0 dB SNR and ×3 gain clipping (scenario s5). STT request `PuYB0sd5pB0`.
- Result: WER 0.043 against the LibriSpeech reference; the clean human clip s1 (`260-123286-0016`, request `FoW-9awBviE`) had WER 0.000.
- Our pipeline still rates s5 quality POOR (clipping + low SNR estimate) and fusion rule F6 returns INSUFFICIENT_EVIDENCE — deliberately conservative, because the *acoustic* model degrades sharply in noise (see EVALUATION.md robustness table).
- Implication: a production version could let semantic evidence through when STT confidence is high even if acoustic quality is poor. Not changed now: fusion rules are frozen for the evaluation.

## F-009 — STT turns spoken amounts into digits and misheard one key verb
- Category: STT on scam-style speech (M6 ablation)
- Input: Gradium TTS voice Tamsin reading "This is your boss, I need a favour that stays between us: wire five thousand dollars to this vendor today." (TTS `FliL3DQKyl0`), then Gradium STT (`HVDNeTDhvQA`).
- Actual: "this is your boss. I need a favour that stays between us. why are $5,000 to this vendor today?"
- Two behaviours: (1) inverse text normalisation — "five thousand dollars" → "$5,000" (helpful for downstream parsing, but it means transcripts contain digit amounts that our redactor masks in evidence); (2) "wire" → "why are", the one content error among 40 synthetic clips (mean WER 1.8 %).
- Effect: semantic risk fell from HIGH to MEDIUM; the message was still flagged (CAUTION). Across the ablation, semantic results on STT transcripts equalled those on the true text (F1 0.903 both).
- Listening check pending (TTS or STT side?).

## F-010 — Text normalisation before Gradium TTS: modest gain, big on numbers
- Category: TTS on hard text (contest kit, M6)
- Setup: 40 kit texts spoken as original and as normalised text (voice Owen), round-trip STT, canonical WER and critical-token preservation (EVALUATION.md §7).
- Result: mean canonical WER 0.328 → 0.308; critical tokens preserved 69.7 % → 73.8 %; *numbers* kind 0.399 → 0.219. Best case `num-003` 0.560 → 0.160 (TTS `ut61UnlCGds` → `YeeMWNdVnUc`, STT in JSON).
- Observation: Gradium's TTS front-end already handles many raw forms ("$1.84B" heard as "$1.84 billion", "3:45pm" as "3.45 p.m."); gains come from compact notation (ranges, "YoY", "$0.93").
- Regressions on *prescription*, *abbreviations*, *mixed* were traced to bugs in our normaliser (now fixed and unit-tested, not re-measured). Single run per condition; differences under ~0.03 are within unmeasured TTS variance.
- Listening check pending for `rx-001` and `mixed-002`, where the transcript alone cannot show which side erred.

## Credit accuracy (not a voice issue)
Second smoke run: estimated 144 credits (127 TTS chars + 17 STT for 8.24 s), provider balance moved 119,873 → 119,728 = **145**. Estimate within 1 credit.
