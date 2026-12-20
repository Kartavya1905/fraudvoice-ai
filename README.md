# FraudVoice AI — trust the conversation, not just the voice

Voice-fraud intelligence built on **Gradium STT and TTS** for the Gradium × TensorTonic Voice Challenge. FraudVoice judges *what a caller asks you to do*, checks *voice authenticity* separately with an AI-voice detector trained in this project, and replies with calm spoken guidance that is verified by a Gradium round trip.

**Deliverable:** [`FraudVoice_TensorTonic.ipynb`](FraudVoice_TensorTonic.ipynb) — one self-contained notebook (7 MB). *Run All* works with no key and no credits (cached Gradium results, labelled CACHED); live mode needs a key plus an explicit confirmation phrase.

## Results (measured 2026-12-19, small samples)
| | |
|---|---|
| Fraud detection, 60 spoken clips, suspicious vs rest | fused F1 0.938, false-alarm rate 2.3 % |
| Perfect synthetic-voice detector on the same clips | F1 0.571, false-alarm rate 54.5 % → authenticity ≠ intent |
| Gradium STT WER, 20 held-out LibriSpeech clips | 3.06 % clean, 2.63 % at 10 dB SNR |
| Trained AI-voice detector (20 Dec), unseen speakers + unseen Gradium voices, 298 clips | AUC 0.999; AI voices caught 94.5 %, humans wrongly flagged 0.8 % |
| Same detector, a TTS engine never seen in training (Windows voices) | caught 47.5 %, "can't tell" 50.0 % |
| AASIST-L baseline, Gradium TTS vs human (test) | AUC 0.4275 → why we trained our own |
| Spoken guidance verified by Gradium round trip | 24 / 24 |
| Contest kit, text normalisation before TTS | critical tokens kept 69.7 % → 73.8 % |

Details: [docs/EVALUATION.md](docs/EVALUATION.md) · Gradium findings with request IDs: [docs/FINDINGS.md](docs/FINDINGS.md) · model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Layout
| Path | What |
|---|---|
| `src/` | gateway & security, audio, Gradium client, trained AI-voice detector (`voice_detector.py`; AASIST-L kept as baseline), semantic engine, fusion, explanations, voice defence, reliability loop, pipeline, result card (`report_view.py`) |
| `tests/` | 177 tests (mock Gradium client; one live test skipped by default) |
| `app/` | upload-first web dashboard (`server.py`, runs on 127.0.0.1) |
| `scripts/` | data preparation, detector training (`train_voice_detector.py`), live demo/evaluation runs (`--authorize` required), notebook build and verification |
| `docs/` | architecture, threat model, data policy, dataset manifest, milestones, decisions, evaluation, findings, demo script, submission checklist |
| `artifacts/` | approved demo audio, cached live results, evaluation outputs |

## Reproduce
```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\verify_offline_demo.py
.venv\Scripts\python.exe scripts\package_assets.py
.venv\Scripts\python.exe scripts\build_notebook.py
.venv\Scripts\python.exe scripts\verify_submission.py
```
Live scripts (`build_demo_assets.py`, `eval_gradium.py`, `generate_synthetic_set.py`, `live_smoke_test.py`) read `GRADIUM_API_KEY` from the environment or a local `.env` (git-ignored, never printed) and refuse to run without `--authorize`. Dataset sources and reproduction steps: [docs/DATASET_MANIFEST.md](docs/DATASET_MANIFEST.md).

## Upload dashboard
Upload a call recording and get a plain-language verdict: what the caller asked for, whether the voice sounds AI-generated, and what to do.
```powershell
.venv\Scripts\python.exe app\server.py
```
Then open http://127.0.0.1:8765. Offline by default: nothing leaves the computer, and only the voice and recording quality are checked. To also check the words, start it with `--live` (reads `GRADIUM_API_KEY` from `.env`, caps the session at `--budget 3000` credits) and tick the consent box for each upload. WAV, MP3, M4A, OGG and WebM are converted to 16 kHz WAV in the browser; uploads stay in memory.

## AI-voice detector
`scripts/train_voice_detector.py` trains FraudVoice-CNN in about 4 minutes on a CPU; data from `scripts/prepare_detector_data.py` (LibriSpeech humans, Gradium TTS from `scripts/generate_detector_set.py`, Windows voices from `scripts/make_sapi_clips.ps1` as an unseen engine). Held-out results are in `models/voice_detector_report.json`.

## Blind end-to-end test
`scripts/generate_e2e_set.py` builds 34 labelled test recordings in `data/evaluation/e2e/` (fictional calls read by unused Gradium voices and by Windows' built-in voices, plus held-out LibriSpeech humans) and hides them behind random ids; `scripts/run_e2e_eval.py --authorize` runs the full pipeline with live Gradium STT and scores it against `labels.csv` afterwards (`--replay <results.csv>` reruns the local stages on saved transcripts at no cost). Results: `data/evaluation/e2e/metrics.json`, `results.csv`, and notebook §7b. English scam calls 8/8 flagged, harmless calls 0/20 flagged; the Spanish scam was missed because transcription and intent rules are English-only. Speech checks are automated (round-trip WER, key phrases, clipping, silence), not human listening.

## Responsible use
Not a security guarantee and not speaker identification: always verify by calling back on a number you already trust. No scam-script generation, voice cloning or detector evasion. Custom recordings stay in memory, go to Gradium only with explicit consent, and are never cached.

## Credits
AASIST / AASIST-L © NAVER Corp. (MIT) — Jung et al., ICASSP 2022. LibriSpeech (CC BY 4.0) — Panayotov et al., 2015. Speech services by Gradium (`gradium==0.6.5`). Contest kit texts by TensorTonic.
