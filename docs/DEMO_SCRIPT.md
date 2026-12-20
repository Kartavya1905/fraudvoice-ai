# Demo video script (≈ 3 minutes)

Record the TensorTonic notebook after **Save & Run All** (or the local `build/run/executed.ipynb`). Speak naturally; times are a guide.

| Time | Show | Say |
|---|---|---|
| 0:00–0:20 | Title cell | "Scammers now use synthetic voices, and 'listen for a robot' no longer works. FraudVoice trusts the conversation, not just the voice — built on Gradium speech-to-text and text-to-speech." |
| 0:20–0:40 | §4 mode cell | "It runs offline by default with real Gradium results recorded earlier and labelled CACHED. Live mode needs a key and an explicit confirmation, and my own recordings only go to Gradium with consent." |
| 0:40–1:20 | Scenario 4 dashboard: play the recording, point at the shaded spans, read the evidence | "A synthetic 'bank' voice asks for a six-digit code and says stay on the line. Gradium STT gives word timestamps, so each warning sign is pinned to the moment it was said." Play the spoken guidance. "The guidance is spoken by Gradium, and checked by sending it back through Gradium STT before it is played." |
| 1:20–1:45 | Scenario 2 and 8 dashboards | "A synthetic pharmacy reminder is low risk — a computer voice is not fraud. An urgent school call is low risk too — urgency alone isn't fraud." |
| 1:45–2:05 | Scenario 5 and 6 | "Very noisy audio, or a vague message, gives 'insufficient evidence' instead of a confident guess." |
| 2:05–2:20 | Follow-up questions | Play "Does synthetic speech mean fraud?" — "No…" |
| 2:20–2:50 | Ablation chart | "Even a perfect synthetic-voice detector would flag 55 % of honest messages. Our fusion gets F1 0.94 with 2 % false alarms. And Gradium STT stays at about 3 % word error even with noise, where the anti-spoofing model falls apart." |
| 2:50–3:00 | Findings table | "Ten findings for Gradium, each with request IDs. Trust the conversation, not just the voice." |

Notes: Scenario 3 is a labelled synthetic stand-in — say so if you show it. Do not show any secrets panel or API key on screen.
