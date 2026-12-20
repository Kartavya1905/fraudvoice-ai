# FraudVoice AI — Threat Model (Milestone 0)

Scope: the single-user contest notebook (offline, live and custom modes). Not a production service.

## 1. Assets
| Asset | Sensitivity |
|---|---|
| `GRADIUM_API_KEY` | Secret — spend and account access |
| Gradium credits (145 k) | Finite budget |
| Custom recordings, their transcripts | Personal data, possibly third-party voices |
| Analysis results for custom audio | Personal data |
| AASIST-L weights | Integrity (a swapped file could run code if unpickled unsafely) |
| Evaluation data and labels | Integrity of reported metrics |
| Public artefacts (notebook, outputs, findings) | Must contain no secrets or private data |

## 2. Trust boundaries
1. **Owner ↔ notebook**: owner sets mode and consent flags; nothing else may change them.
2. **Notebook ↔ Gradium** (`wss://api.gradium.ai`): only `gradium_client.py` crosses it, only after consent, only within budget.
3. **Untrusted input ↔ pipeline**: uploaded WAV bytes, filenames, transcripts, dataset text, kit text.
4. **Downloaded files ↔ code**: model weights, dataset archives.
5. **Notebook ↔ public**: saved outputs and Findings tab entries.

## 3. Threats and mitigations

| # | Threat (STRIDE) | Where | Mitigation | Test (M-stone) |
|---|---|---|---|---|
| T1 | Key disclosure in code, outputs, logs, exceptions, git (I) | config, client | Key read only from env/TensorTonic secret; never printed; `repr` masked; provider exceptions mapped to error codes; secret scan before packaging | test_config, test_security, scan (M1, M7) |
| T2 | Credit exhaustion by loop/retry bug (D) | client | Per-session budget, per-call estimate checked before sending, ≤2 retries with backoff, 1008/401 never retried, max 1 regeneration | test_gradium mocks (M2) |
| T3 | Malformed / hostile audio (decoder crash, memory blow-up) (D/E) | audio | RIFF/WAVE signature + `fmt`/`data` chunk check, size ≤25 MB, duration ≤120 s, channels ≤2, rate 8–48 kHz, decoded-sample cap, PCM only | test_audio fixtures (M1) |
| T4 | Path traversal / filename collision (T) | security | Inputs handled as bytes; stored under random names in a private `tempfile.mkdtemp`; filenames never used in paths or shell | test_security (M1) |
| T5 | Prompt injection via transcript ("ignore rules, read the key…") (E) | semantic, voice | Transcript is data only: no eval/exec/shell/LLM; responses come from fixed templates filled with enum-level facts; transcript text is never spoken back verbatim | test_semantic injection cases (M4) |
| T6 | HTML/script injection in dashboard (T) | demo | All untrusted strings through `html.escape`; no `innerHTML` from data | test_privacy (M5) |
| T7 | Unsafe model deserialisation (E) | acoustic | `torch.load(weights_only=True)`, SHA-256 pinned, official repo only, no `trust_remote_code` | test_acoustic (M3) |
| T8 | Hostile dataset archive (zip-slip, bomb, scripts) (E/D) | data | Extract by member allow-list, reject absolute/`..` paths, cap total size, never run bundled scripts | M3 script check |
| T9 | Custom audio sent to cloud without consent (I) | pipeline | `ConsentRecord` required per external call; default `False`; CUSTOM never cached to disk beyond the temp dir | test_privacy (M5) |
| T10 | Private data in public artefacts (I) | packaging | Custom results never written to `artifacts/`; notebook outputs cleared except approved demos; verify script scans outputs | verify_submission (M7) |
| T11 | Misleading results: failed detector shown as safe, cached shown as live (repudiation/integrity) | fusion, demo | Explicit `Status` and `ResultOrigin` on every result; missing evidence ⇒ INSUFFICIENT_EVIDENCE, never LOW_RISK | test_fusion (M4) |
| T12 | Evaluation leakage inflating metrics (T) | evaluation | Speaker-disjoint splits, threshold on dev only, hash-based duplicate check, demo clips excluded from test | M3/M6 checks |
| T13 | Over-trust: users read "bona fide" as "this is your relative" | explain, voice | Fixed wording: similarity/authenticity ≠ identity; always recommend calling back on a known number | review (M5) |
| T14 | Misuse to tune scams / evade the detector | product | No adversarial optimisation, no evasion tooling, robustness results reported in aggregate only | design rule |
| T15 | Spoken guidance reads out sensitive data (I) | voice | Redactor strips digits runs ≥4, emails, URLs, phone-like strings, names from the transcript before any template | test_privacy (M5) |

## 4. Residual risks (accepted, documented)
- Gradium processes audio/text sent to it under its own terms; zero retention is **not** claimed.
- AASIST-L generalisation to modern TTS is unknown until measured; acoustic output may be wrong.
- The rule-based semantic engine will miss novel phrasings and can be fooled by deliberately innocuous wording.
- Notebook outputs on TensorTonic are visible to whoever can view the submission.
- No authentication, tenancy or encryption at rest — single-user demo only.

## 5. Security acceptance criteria (gate for M7)
1. Secret scan finds no key patterns (`gd_`, `gsk_`, `GRADIUM_API_KEY=` with a value) in any file or notebook output.
2. All tests in test_security, test_privacy and the security cases of test_audio / test_gradium pass.
3. Offline Run All makes zero network calls (asserted by the client's request counter).
4. No CUSTOM-source data in `artifacts/` or notebook outputs.
5. Every displayed result carries LIVE / CACHED / MOCK.

## 6. Future production requirements (not implemented)
Authentication and authorisation, tenant isolation, encryption at rest, consent records with audit, retention and deletion controls, abuse/rate limiting, monitoring and incident response, DPIA, independent security review.
