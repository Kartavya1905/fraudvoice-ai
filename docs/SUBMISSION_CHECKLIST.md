# Submission checklist

Deadline: **Sun 20 Dec 2026, 15:30 UTC** (9:00 PM IST / 10:30 AM EST).

## Done by Claude (verified 2026-12-19)
- [x] `FraudVoice_TensorTonic.ipynb` built from the tested sources (`scripts/build_notebook.py`), 7.05 MB, no stored outputs
- [x] `scripts/verify_submission.py`: 14/14 — clean-kernel Run All with no key in ~27 s, zero network attempts, asset integrity, frozen-rule hashes, demo decisions identical to the live run, charts rendered, no secrets / e-mails / local paths
- [x] Embedded asset bundle scanned: no personal data or paths
- [x] `pytest`: 168 passed, 1 skipped (live test)
- [x] Findings F-001…F-010 with Gradium request IDs (`docs/FINDINGS.md`, also §8 of the notebook)
- [x] Gradium credits: 36,600 used of 120,000; provider balance 83,400

## Owner steps (in order)
1. Open the challenge's hosted notebook on TensorTonic (signed in, registered).
2. Upload / import `FraudVoice_TensorTonic.ipynb` (replace the starter content).
3. Optional for live mode: add `GRADIUM_API_KEY` as a notebook secret. The notebook reads it from environment variables; if TensorTonic exposes secrets differently, leave MODE offline — the cached run is complete.
4. **Save Version → Save & Run All**. Expect "integrity OK", "network attempts in offline mode: 0", 8 dashboards, 3 charts. If torch is missing there, the acoustic stage shows UNAVAILABLE; everything else still runs.
5. Findings tab: add F-001…F-010 (titles + request IDs from `docs/FINDINGS.md`).
6. Record and attach the demo video (`docs/DEMO_SCRIPT.md`).
7. **Submit project** before the deadline.
