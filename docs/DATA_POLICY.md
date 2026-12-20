# FraudVoice AI — Data Policy (initial, Milestone 0)

## Data classes
| Class | Examples | Stored? | May go to Gradium? | May appear in public artefacts? |
|---|---|---|---|---|
| Fictional demo text | scenario scripts written for this project with placeholders | yes | yes | yes |
| Gradium-generated demo audio | TTS of fictional scripts | yes (`artifacts/approved_demo_audio/`) | yes (round-trip STT) | yes, labelled synthetic |
| Consented owner recordings | owner reads fictional scripts | yes, only with owner's written OK in chat | yes, with consent | only if owner approves each clip |
| Licensed public datasets | LibriSpeech subset (CC BY 4.0), contest kit | yes (`data/raw/`, git-ignored) | small subset for STT WER | metrics and IDs only, not raw audio |
| Custom audio (Mode C) | anything the user uploads | temp dir only, deleted after run | only with `allow_external_stt=True` | **never** |
| Secrets | API key | env only | header only | **never** |

## Rules
1. No real people's identities, real account numbers, phone numbers or addresses in scripts: use placeholders such as "your grandson", "[BANK]", "a gift card".
2. Scripts are written to be recognisable as fraud patterns for detection, never optimised to persuade.
3. Owner recordings: the owner's own voice only, reading fictional text, after explicit consent; no third-party voices.
4. No speaker embeddings are created in the MVP.
5. Custom transcripts are held in memory only; audit events store stage, status, timings and credit estimates — never text or audio.
6. Session reset clears in-memory results, consent and the temp dir.
7. Gradium's own retention is governed by Gradium's terms; this project does not claim zero retention.
8. Licences and attributions are kept in DATASET_MANIFEST.md; datasets are not redistributed in the submission beyond what their licence allows (CC BY 4.0 requires attribution).
9. Kaggle: not needed for the MVP (authoritative sources cover it). If ever used, only through the owner's session, no cookie or token access, no new terms accepted without asking.
