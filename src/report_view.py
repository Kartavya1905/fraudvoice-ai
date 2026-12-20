"""Plain-language result card for one analysed recording.

Used by the upload web app (app/server.py) and the notebook. Self-contained
HTML + CSS, no JavaScript needed, so it renders the same in a browser and in
a notebook output. Every result says where it came from: Gradium (live),
Gradium (saved result) or "on this computer".
"""
from __future__ import annotations

import base64
import html

import numpy as np

from .contracts import Authenticity, CautionLevel, QualityStatus, ResultOrigin, SemanticRisk, Status

VERDICT = {
    CautionLevel.HIGH_RISK: ("Likely a scam", "Several warning signs of a scam were found.", "high", "!"),
    CautionLevel.CAUTION: ("Be careful", "Some warning signs were found. Check before you act.", "warn", "!"),
    CautionLevel.LOW_RISK: ("No scam signs found", "Nothing in this call asked for money, codes or access.", "ok", "✓"),
    CautionLevel.INSUFFICIENT_EVIDENCE: ("Not enough to judge", "The recording does not give enough clear information.", "info", "?"),
    CautionLevel.ANALYSIS_UNAVAILABLE: ("Could not analyse", "The analysis could not run on this recording.", "info", "?"),
}
SIGN_NAMES = {
    "FINANCIAL_REQUEST": "Asks for money", "CREDENTIAL_REQUEST": "Asks for a code or password",
    "REMOTE_ACCESS": "Asks for remote access", "URGENCY": "Rushes you", "SECRECY": "Asks you to keep it secret",
    "THREAT": "Makes threats", "VERIFICATION_BYPASS": "Tells you not to hang up or check",
    "IMPERSONATION": "Claims to be someone you trust", "REDIRECTION": "Sends you to a new number or link",
    "INSTRUCTION_INJECTION": "Tries to instruct the analysis tool (ignored)",
}
ORIGIN = {ResultOrigin.LIVE: "Gradium · live (LIVE)", ResultOrigin.CACHED: "Gradium · saved result (CACHED)",
          ResultOrigin.LOCAL: "On this computer (LOCAL)", ResultOrigin.MOCK: "Test data (MOCK)"}
QUALITY = {QualityStatus.GOOD: ("Good", "ok"), QualityStatus.FAIR: ("Fair", "warn"),
           QualityStatus.POOR: ("Poor", "high"), QualityStatus.UNUSABLE: ("Unusable", "high")}

CSS = """
.fvr{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#1d2433;background:#f5f7fb;
 border-radius:16px;padding:20px;max-width:1040px;margin:0 auto;line-height:1.45;font-size:15px}
.fvr *{box-sizing:border-box}
.fvr h3{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#5b6478;margin:0 0 10px;font-weight:650}
.fvr .card{background:#fff;border:1px solid #e3e7ef;border-radius:14px;padding:16px 18px;margin-top:14px}
.fvr .verdict{display:flex;gap:18px;align-items:flex-start;border-radius:16px;padding:20px 22px;color:#fff}
.fvr .verdict.high{background:#c62f3a}.fvr .verdict.warn{background:#b9620d}
.fvr .verdict.ok{background:#1f7a4d}.fvr .verdict.info{background:#46556e}
.fvr .vicon{flex:0 0 56px;height:56px;border-radius:50%;background:rgba(255,255,255,.2);display:flex;
 align-items:center;justify-content:center;font-size:32px;font-weight:800}
.fvr .vtitle{font-size:30px;font-weight:800;margin:0;line-height:1.15}
.fvr .vsub{font-size:16px;margin:4px 0 0;opacity:.95}
.fvr .todo{margin:12px 0 0;padding-left:20px}.fvr .todo li{margin:3px 0}
.fvr .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:820px){.fvr .grid{grid-template-columns:1fr}}
.fvr .grid .card{margin-top:14px}
.fvr .big{font-size:20px;font-weight:750;margin:2px 0 6px}
.fvr .big.high{color:#b3202c}.fvr .big.warn{color:#9a5008}.fvr .big.ok{color:#17673f}.fvr .big.info{color:#46556e}
.fvr .pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:650}
.fvr .pill.high{background:#fde3e5;color:#9d1c27}.fvr .pill.warn{background:#fdecd6;color:#8a4706}
.fvr .pill.ok{background:#dcf2e6;color:#145c38}.fvr .pill.info{background:#e6eaf2;color:#3a4760}
.fvr .src{font-size:11.5px;color:#6b7488;margin-top:8px}
.fvr .muted{color:#5b6478;font-size:13.5px}
.fvr ul.signs{list-style:none;padding:0;margin:6px 0 0}
.fvr ul.signs li{padding:5px 0;border-top:1px solid #eef1f6}.fvr ul.signs li:first-child{border-top:0}
.fvr .meter{position:relative;height:12px;border-radius:6px;margin:12px 0 4px;
 background:linear-gradient(90deg,#cfe9dc 0 35%,#e6eaf2 35% 65%,#f6d3d6 65% 100%)}
.fvr .meter .dot{position:absolute;top:-5px;width:4px;height:22px;border-radius:2px;background:#1d2433}
.fvr .scale{display:flex;justify-content:space-between;font-size:11.5px;color:#6b7488}
.fvr .ev{display:flex;gap:12px;padding:9px 0;border-top:1px solid #eef1f6}.fvr .ev:first-of-type{border-top:0}
.fvr .num{flex:0 0 24px;height:24px;border-radius:50%;color:#fff;font-size:12px;font-weight:700;
 display:flex;align-items:center;justify-content:center}
.fvr .time{font-variant-numeric:tabular-nums;color:#5b6478;font-size:13px}
.fvr .quote{color:#3a4760;font-style:italic}
.fvr audio{width:100%;margin:6px 0 2px}
.fvr svg{width:100%;height:auto;display:block}
.fvr details{margin-top:14px}.fvr summary{cursor:pointer;color:#3a4760;font-weight:600}
.fvr table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}
.fvr td{padding:4px 8px;border-top:1px solid #eef1f6;vertical-align:top;color:#1d2433;background:transparent}
.fvr td:first-child{color:#5b6478;width:38%}
.fvr .transcript{font-size:15.5px}
"""
SPAN_COLORS = ["#c62f3a", "#b9620d", "#7048c6", "#1f6fb8", "#1f7a4d", "#8a5a14"]


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def _audio_tag(wav: bytes | None) -> str:
    if not wav:
        return ""
    return f'<audio controls preload="none" src="data:audio/wav;base64,{base64.b64encode(wav).decode()}"></audio>'


def _waveform_svg(x: np.ndarray | None, duration: float, spans: list[tuple[float, float, str]],
                  window_probs: list[tuple[float, float, float]]) -> str:
    if x is None or len(x) == 0 or duration <= 0:
        return ""
    W, H, strip = 1000, 110, 16
    n = 400
    x = np.asarray(x, dtype=np.float32)
    chunks = np.array_split(np.abs(x), n)
    peaks = np.array([float(c.max()) if len(c) else 0.0 for c in chunks])
    peaks = peaks / (peaks.max() or 1.0)
    mid = H / 2
    bars = "".join(f'<rect x="{i * W / n:.1f}" y="{mid - p * (mid - 6):.1f}" width="{W / n * 0.7:.2f}" '
                   f'height="{max(p * (mid - 6) * 2, 1):.1f}" fill="#7d8aa6"/>' for i, p in enumerate(peaks))
    shades = "".join(f'<rect x="{a / duration * W:.1f}" y="0" width="{max((b - a) / duration * W, 3):.1f}" height="{H}" '
                     f'fill="{c}" fill-opacity="0.18" stroke="{c}" stroke-opacity="0.6"/>' for a, b, c in spans)
    labels = "".join(f'<circle cx="{(a / duration) * W + 11:.1f}" cy="12" r="9" fill="{c}"/>'
                     f'<text x="{(a / duration) * W + 11:.1f}" y="16" font-size="11" fill="#fff" text-anchor="middle" '
                     f'font-weight="700">{i + 1}</text>' for i, (a, b, c) in enumerate(spans))
    heat = ""
    if window_probs:
        for a, b, p in window_probs:
            col = "#c62f3a" if p >= 0.65 else ("#1f7a4d" if p <= 0.35 else "#9aa4b8")
            heat += (f'<rect x="{a / duration * W:.1f}" y="{H + 8}" width="{max(min(b, duration) - a, 0.05) / duration * W:.1f}" '
                     f'height="{strip}" fill="{col}" fill-opacity="{0.25 + 0.6 * abs(p - 0.5) * 2:.2f}"/>')
        heat = f'<g>{heat}</g><text x="0" y="{H + strip + 22}" font-size="12" fill="#5b6478">AI-voice check per 2-second window: green = sounds human, red = sounds AI-generated</text>'
    ticks = ""
    step = 1 if duration <= 12 else (5 if duration <= 60 else 10)
    for s in range(0, int(duration) + 1, step):
        ticks += f'<text x="{min(s / duration * W, W - 12):.1f}" y="{H + (strip + 44 if heat else 16)}" font-size="11" fill="#6b7488">{s}s</text>'
    total_h = H + (strip + 50 if heat else 22)
    return (f'<svg viewBox="0 0 {W} {total_h}" role="img" aria-label="Waveform of the recording">'
            f'{shades}{bars}{labels}{heat}{ticks}</svg>')


def render_report(r, *, title: str | None = None, note: str = "") -> str:
    a = r.assessment
    v_title, v_sub, v_cls, v_icon = VERDICT[a.caution_level]
    sub = r.explanation.headline or v_sub
    actions = list(a.recommended_actions or r.explanation.actions)
    todo = "".join(f"<li>{esc(t)}</li>" for t in actions)

    # --- what was said
    tr, sem = r.transcript, r.semantic
    have_text = tr.status in (Status.AVAILABLE, Status.INSUFFICIENT_EVIDENCE) and bool(tr.transcript)
    if not have_text:
        said_big, said_cls = "Not checked", "info"
        said_body = ('<p class="muted">No transcript, so the words could not be checked. '
                     'Allow Gradium to transcribe the recording to check what the caller asked for.</p>')
    else:
        cats = []
        for ind in (sem.indicators if sem else ()):
            if ind.mode == "direct" and ind.category not in cats:
                cats.append(ind.category)
        risk = sem.risk if sem else SemanticRisk.UNAVAILABLE
        said_big, said_cls = {SemanticRisk.HIGH: ("Scam tactics found", "high"),
                              SemanticRisk.MEDIUM: ("Some warning signs", "warn"),
                              SemanticRisk.LOW: ("Minor signs only", "warn"),
                              SemanticRisk.NONE: ("No scam tactics", "ok")}.get(risk, ("Not checked", "info"))
        if sem and sem.educational_context and cats:
            said_body = '<p class="muted">Scam words appear, but in an educational or warning context.</p>'
        elif cats:
            said_body = '<ul class="signs">' + "".join(f"<li>⚠ {esc(SIGN_NAMES.get(c, c))}</li>" for c in cats) + "</ul>"
        else:
            said_body = '<p class="muted">No request for money, codes or access, and no pressure tactics.</p>'
    said_src = ORIGIN.get(tr.origin, "") if have_text else ""

    if not have_text and a.caution_level is CautionLevel.INSUFFICIENT_EVIDENCE:
        v_title = "Words not checked"
        sub = ("Only the voice and the recording quality were checked, because the recording was not transcribed. "
               "To check what the caller asked you to do, allow Gradium transcription and upload it again.")

    # --- the voice
    ac = r.acoustic
    p = ac.score if ac.score_type == "probability_ai_generated" else None
    voice_map = {Authenticity.LIKELY_SYNTHETIC: ("Sounds AI-generated", "high"),
                 Authenticity.LIKELY_BONAFIDE: ("Sounds like a real person", "ok"),
                 Authenticity.UNCERTAIN: ("Can't tell", "info"),
                 Authenticity.UNAVAILABLE: ("Not checked", "info")}
    voice_big, voice_cls = voice_map[ac.classification]
    if p is not None:
        voice_body = (f'<div class="muted">AI-voice score: <b>{p:.0%}</b></div>'
                      f'<div class="meter"><div class="dot" style="left:calc({p * 100:.1f}% - 2px)"></div></div>'
                      '<div class="scale"><span>human</span><span>can\'t tell</span><span>AI-generated</span></div>'
                      '<p class="muted" style="margin:8px 0 0">An AI voice is not proof of a scam, and a human voice is not proof of safety.</p>')
        if ac.classification is Authenticity.UNCERTAIN and r.metadata.quality_status is QualityStatus.POOR:
            voice_body += '<p class="muted">Recording too noisy to judge the voice reliably.</p>'
    else:
        reason = ac.limitations[0] if ac.limitations else ""
        voice_body = f'<p class="muted">{esc(reason)}</p>'

    # --- quality
    md = r.metadata
    q_big, q_cls = QUALITY[md.quality_status]
    q_notes = "".join(f"<li>{esc(n)}</li>" for n in md.quality_notes)
    q_body = (f'<p class="muted">{md.duration_seconds:.1f} s of audio, {md.speech_seconds:.1f} s of speech.</p>'
              + (f'<ul class="todo muted">{q_notes}</ul>' if q_notes else ""))

    # --- evidence with timestamps
    items = sorted((e for e in a.evidence_items if e.timestamp_start is not None), key=lambda e: e.timestamp_start)
    spans, ev_html = [], ""
    for i, e in enumerate(items):
        c = SPAN_COLORS[i % len(SPAN_COLORS)]
        spans.append((e.timestamp_start, e.timestamp_end or e.timestamp_start, c))
        quote = e.supporting_context
        quote_html = f'<div class="quote">"{esc(quote)}"</div>' if quote and e.source_component != "acoustic" else \
            (f'<div class="muted">{esc(quote)}</div>' if quote else "")
        ev_html += (f'<div class="ev"><div class="num" style="background:{c}">{i + 1}</div><div>'
                    f'<div><b>{esc(e.redacted_description)}</b> <span class="time">'
                    f'{e.timestamp_start:.1f}–{(e.timestamp_end or e.timestamp_start):.1f} s</span></div>{quote_html}</div></div>')
    win = []
    if p is not None and ac.segment_scores:
        from .voice_detector import crops  # same windows the detector scored
        _, wspans = crops(np.zeros(max(int(md.duration_seconds * 16000), 1), dtype=np.float32))
        win = [(s, e, prob) for (s, e), prob in zip(wspans, ac.segment_scores)]
    wave = _waveform_svg(r.waveform_16k, md.duration_seconds, spans, win)

    # --- spoken warning
    g = r.guidance
    has_audio = g is not None and bool(g.wav_bytes)
    if has_audio:
        verified = g.response.verification_status == "VERIFIED"
        spoken = (_audio_tag(g.wav_bytes) + '<div class="src">'
                  + esc(ORIGIN.get(g.response.origin, "")) + " · voice by Gradium"
                  + (" · checked by listening back: every key phrase is there ✓" if verified else
                     f" · listen-back check: {esc(g.response.verification_status)}") + "</div>")
    else:
        spoken = '<p class="muted">No spoken version for this result: the written advice applies.</p>'

    # --- details
    rows = [("Decision rule", f"{a.policy_rule_id} · confidence {a.confidence_status}"),
            ("Voice detector", f"{ac.detector_name} ({ORIGIN.get(ac.origin, '')})"),
            ("Transcript", f"{ORIGIN.get(tr.origin, '')}" + (f" · request {tr.request_id}" if tr.request_id else "")
             if have_text else "not available"),
            ("Spoken advice", (ORIGIN.get(g.response.origin, "") + (f" · request {g.response.request_id}" if g.response.request_id else ""))
             if has_audio else "text only"),
            ("Timing", " · ".join(f"{k} {v:.0f} ms" for k, v in r.timings_ms.items()))]
    details = "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in rows)
    lims = "".join(f"<li>{esc(x)}</li>" for x in dict.fromkeys(a.limitations + ac.limitations))

    head = f'<div class="muted" style="margin-bottom:10px"><b>{esc(title)}</b>{" · " + esc(note) if note else ""}</div>' if title else ""
    transcript_html = (f'<div class="card"><h3>What was said</h3><div class="transcript">{esc(tr.transcript)}</div>'
                       f'<div class="src">{esc(said_src)}</div></div>') if have_text else ""
    return f"""<div class="fvr"><style>{CSS}</style>{head}
<div class="verdict {v_cls}"><div class="vicon">{v_icon}</div><div>
<p class="vtitle">{esc(v_title)}</p><p class="vsub">{esc(sub)}</p>
{f'<ul class="todo">{todo}</ul>' if todo else ''}</div></div>
<div class="grid">
<div class="card"><h3>1 · What the caller asked for</h3><div class="big {said_cls}">{esc(said_big)}</div>
{said_body}<div class="src">{esc(said_src)}</div></div>
<div class="card"><h3>2 · Is the voice AI-generated?</h3><div class="big {voice_cls}">{esc(voice_big)}</div>{voice_body}
<div class="src">{esc(ORIGIN.get(ac.origin, ''))} · trained FraudVoice detector</div></div>
<div class="card"><h3>3 · Recording quality</h3><div class="big {q_cls}">{esc(q_big)}</div>
{q_body}<div class="src">On this computer</div></div>
</div>
<div class="card"><h3>The recording</h3>{_audio_tag(r.audio_wav)}{wave}</div>
{f'<div class="card"><h3>Why: moments that matter</h3>{ev_html}</div>' if ev_html else ''}
{transcript_html}
<div class="card"><h3>Spoken warning</h3><div>{esc(r.guidance_text)}</div>{spoken}</div>
<details><summary>Technical details and limitations</summary><table>{details}</table>
<ul class="todo muted">{lims}</ul></details>
</div>"""
