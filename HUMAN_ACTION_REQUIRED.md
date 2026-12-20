# Human actions required (owner only)

Items Claude cannot or must not do. Everything else is done or in progress. Updated 2026-12-20.

| # | Action | Why only you | Blocks |
|---|---|---|---|
| H1 | Confirm you are registered for the Gradium × TensorTonic challenge (entry closed 15 Dec) | account status | submission |
| H2 | In the TensorTonic hosted notebook: upload/import the **rebuilt (20 Dec, detector + blind end-to-end test version, §7b)** `FraudVoice_TensorTonic.ipynb` — if you already uploaded the detector version, re-upload this one and Save Version again (the earlier verified copy is in `build/backup/` if you prefer it), add `GRADIUM_API_KEY` as a notebook secret (optional — offline mode needs no key), **Save Version → Save & Run All**, check the run, then **Submit project** before **20 Dec 15:30 UTC** | account sign-in, credentials, official submission | submission |
| H3 | Paste finding IDs F-001…F-010 into the notebook's Findings tab (request IDs listed in `docs/FINDINGS.md`) | in-account form | findings score |
| H4 | Listening checks (optional, ~5 min): files listed in `docs/FINDINGS.md` marked "pending" | human hearing | findings marked pending until done |
| H5 | Record the demo video (script in `docs/DEMO_SCRIPT.md`) | your voice/screen | 5 % of score |
| H6 | Optional: record the fictional Scenario 3 script in your own voice to replace the labelled stand-in | consent to use your voice | nothing (stand-in is labelled) |
| H7 | Optional, no longer needed for the evaluation (replaced by the automated blind test, §7b): test the upload dashboard with your own recordings (`app/server.py --live`, see README). A few clips of your own voice are the best check of the AI-voice detector on a real microphone | your voice, consent | nothing |

## Status 2026-12-20 15:00 UTC (done in Chrome by Claude)
- Notebook loaded into the official TensorTonic notebook (platform variant `build/platform/FraudVoice_TensorTonic_platform.ipynb`: no %%writefile, no top-level await, asset bundle uploaded to Files as `fraudvoice_assets.part00-06`, CPU torch installed in cell 1).
- Version 1 "FraudVoice AI - final (offline demo + blind test)" saved with Save & Run All (53 cells, 4 findings), run had no errors.
- Findings tab: 4 findings with session IDs (ut61UnlCGds, 7Sd4KROfB8g, HVDNeTDhvQA, jdiVbhuZDuE).
- Feedback for Gradium: sent (page shows "Your team has sent the Feedback for Gradium form").
- Submit dialog filled (version 1, name, description, notes); Submit enabled. **Only remaining action: press Submit** (deadline shown on the page: 21 Dec 2026 7:00 AM IST).
- Demo video: not made (needs your X post); optional, 5%.
- **Submitted 2026-12-20: contest page shows "Version 2 submitted".**
