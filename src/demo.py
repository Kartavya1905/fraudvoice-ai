"""Notebook dashboard: plain HTML + inline audio + a matplotlib waveform of the
real samples. Every untrusted string goes through `safe_html`. Works without
ipywidgets; `display(HTML(render_dashboard(...)))` is all a notebook needs."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np

from .contracts import Authenticity, CautionLevel, ResultOrigin, Status
from .security import safe_html as h

LEVEL_STYLE = {
    CautionLevel.HIGH_RISK: ("#e5484d", "⛔", "HIGH RISK"),
    CautionLevel.CAUTION: ("#f5a524", "⚠", "CAUTION"),
    CautionLevel.LOW_RISK: ("#2bb3a3", "✔", "LOW RISK"),
    CautionLevel.INSUFFICIENT_EVIDENCE: ("#8b95a5", "?", "INSUFFICIENT EVIDENCE"),
    CautionLevel.ANALYSIS_UNAVAILABLE: ("#8b95a5", "–", "ANALYSIS UNAVAILABLE"),
}
ORIGIN_STYLE = {ResultOrigin.LIVE: "#2bb3a3", ResultOrigin.CACHED: "#7aa2f7", ResultOrigin.MOCK: "#f5a524",
                ResultOrigin.LOCAL: "#a0a8b8"}
CSS = """
<style>
.fv{font-family:Inter,Segoe UI,system-ui,sans-serif;background:#0f1726;color:#e6ebf2;border-radius:14px;padding:18px 20px;
    max-width:980px;line-height:1.45;font-size:14px}
.fv h2{margin:0;font-size:20px}.fv h3{margin:14px 0 6px;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#9fb0c8}
.fv .row{display:flex;gap:12px;flex-wrap:wrap}.fv .card{background:#16213a;border-radius:10px;padding:10px 12px;flex:1;min-width:200px}
.fv .chip{display:inline-block;border-radius:999px;padding:1px 9px;font-size:11px;font-weight:600;margin-right:6px;color:#0f1726}
.fv .big{font-size:22px;font-weight:700}.fv .muted{color:#9fb0c8;font-size:12px}
.fv ul{margin:4px 0 0 18px;padding:0}.fv li{margin:2px 0}.fv audio{width:100%;margin-top:4px}
.fv table{border-collapse:collapse;width:100%;font-size:12px}.fv td,.fv th{border-bottom:1px solid #24304a;padding:3px 6px;text-align:left}
.fv h2,.fv table,.fv tr,.fv td,.fv summary{color:#e6ebf2 !important;background:transparent !important}
.fv th{color:#9fb0c8 !important;background:transparent !important}
</style>"""


def chip(text: str, color: str) -> str:
    return f'<span class="chip" style="background:{color}">{h(text)}</span>'


def origin_chip(origin: ResultOrigin) -> str:
    return chip(origin.value, ORIGIN_STYLE[origin])


def audio_tag(wav: bytes | None) -> str:
    if not wav:
        return '<div class="muted">No audio available.</div>'
    return f'<audio controls src="data:audio/wav;base64,{base64.b64encode(wav).decode()}"></audio>'


def waveform_png(x16: np.ndarray, sr: int = 16_000, marks: list[tuple[float, float, str]] | None = None) -> str:
    """Plot the actual samples (min/max envelope) with evidence spans. Returns base64 PNG."""
    from matplotlib.figure import Figure  # object API: leaves the notebook's plotting backend alone
    x = np.asarray(x16, dtype=np.float32)
    bins = max(1, len(x) // 2000)
    n = len(x) // bins
    env = x[: n * bins].reshape(n, bins)
    t = np.arange(n) * bins / sr
    fig = Figure(figsize=(9.4, 1.6), dpi=100)
    ax = fig.add_subplot()
    fig.patch.set_facecolor("#16213a"); ax.set_facecolor("#16213a")
    ax.fill_between(t, env.min(axis=1), env.max(axis=1), color="#7aa2f7", linewidth=0)
    for (a, b, color) in marks or []:
        ax.axvspan(a, b, color=color, alpha=0.28)
    ax.set_xlim(0, len(x) / sr); ax.set_ylim(-1, 1)
    ax.tick_params(colors="#9fb0c8", labelsize=8); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("seconds", color="#9fb0c8", fontsize=8)
    buf = io.BytesIO()
    fig.tight_layout(); fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    return base64.b64encode(buf.getvalue()).decode()


def render_dashboard(r, scenario: dict | None = None, mode_label: str = "OFFLINE", gradium_status: str = "",
                     model_status: str = "") -> str:
    a, e, m = r.assessment, r.explanation, r.metadata
    color, icon, label = LEVEL_STYLE[a.caution_level]
    sev_color = {"HIGH": "#e5484d", "MEDIUM": "#f5a524", "LOW": "#8bd5ca", "INFO": "#8b95a5"}
    marks = [(ev.timestamp_start, ev.timestamp_end, sev_color[ev.severity.value]) for ev in a.evidence_items
             if ev.timestamp_start is not None]
    png = waveform_png(r.waveform_16k, marks=marks)
    title = scenario["title"] if scenario else "Custom recording"
    goal = scenario.get("design_goal", "") if scenario else ""
    tr = r.transcript
    ac = r.acoustic
    score = "n/a" if ac.score is None else f"{ac.score:+.2f} (uncalibrated logit)"
    g = r.guidance
    has_audio = g is not None and bool(g.wav_bytes)
    parts = [CSS, '<div class="fv">',
             # A header
             f'<div class="row" style="align-items:center;justify-content:space-between"><h2>FraudVoice AI</h2>'
             f'<div>{chip("MODE: " + mode_label, "#c9d4e5")}{chip("Gradium: " + gradium_status, "#c9d4e5")}'
             f'{chip("Acoustic model: " + model_status, "#c9d4e5")}</div></div>',
             f'<div class="muted">Trust the conversation, not just the voice.</div>',
             # B input
             f'<h3>Audio input</h3><div class="card"><b>{h(title)}</b> <span class="muted">{h(goal)}</span>'
             f'<div class="muted">Source: {h(scenario.get("audio_source", "custom upload") if scenario else "custom upload")} · '
             f'{m.duration_seconds:.1f} s · {m.sample_rate} Hz · quality {h(m.quality_status.value)}'
             f'{(" — " + h("; ".join(m.quality_notes))) if m.quality_notes else ""}</div>'
             f'{audio_tag(r.audio_wav)}<img style="width:100%;margin-top:6px" src="data:image/png;base64,{png}"/>'
             f'<div class="muted">Waveform of the actual samples; shaded spans mark timestamped evidence.</div></div>',
             # C risk
             '<h3>Risk assessment</h3><div class="row">',
             f'<div class="card" style="border-left:6px solid {color}"><div class="big" style="color:{color}">{icon} {label}</div>'
             f'<div>{h(e.headline)}</div><div class="muted">Policy rule {h(a.policy_rule_id)} · confidence {h(a.confidence_status)}</div></div>',
             f'<div class="card"><b>Conversation (intent)</b><div class="big">{h(a.semantic_risk.value)}</div>'
             f'<div class="muted">Indicators: {h(", ".join(r.semantic.direct_categories) if r.semantic and r.semantic.direct_categories else "none")}</div></div>',
             f'<div class="card"><b>Voice authenticity</b> {origin_chip(ac.origin)}<div class="big">{h(a.authenticity_status.value)}</div>'
             f'<div class="muted">{h(ac.detector_name)} score {h(score)} · status {h(ac.status.value)}</div></div></div>',
             # D explanation
             '<h3>Why</h3><div class="card"><ul>' + "".join(f"<li>{h(x)}</li>" for x in e.reasons) + "</ul>"
             + (("<b>Evidence</b><ul>" + "".join(f"<li>{h(x)}</li>" for x in e.evidence_lines) + "</ul>") if e.evidence_lines else
                '<div class="muted">No suspicious statements were found.</div>')
             + f'<div class="muted" style="margin-top:6px">{h(e.authenticity_note)}</div>'
             + f'<div class="muted">{h(e.detectors_line)}</div>'
             + "<details><summary class='muted'>Limitations</summary><ul>" + "".join(f"<li class='muted'>{h(x)}</li>" for x in e.limitations) + "</ul></details></div>",
             # transcript
             f'<h3>Transcript {origin_chip(tr.origin) if tr.transcript else chip("NOT AVAILABLE", "#a0a8b8")}</h3><div class="card">'
             + (f'{h(tr.transcript)}<div class="muted">Gradium STT · request {h(tr.request_id or "-")} · '
                f'{"" if tr.latency_ms is None else f"{tr.latency_ms:.0f} ms"}</div>' if tr.transcript else
                f'<div class="muted">No transcript ({h(tr.status.value)}). {h(" ".join(tr.limitations))}</div>') + "</div>",
             # E voice defence
             f'<h3>Voice defence {origin_chip(g.response.origin) if has_audio else chip("TEXT ONLY", "#a0a8b8")}</h3><div class="card">'
             f'<b>Recommended actions</b><ul>' + "".join(f"<li>{h(x)}</li>" for x in a.recommended_actions) + "</ul>"
             f'<div style="margin-top:6px"><b>Spoken guidance</b> ({h(r.guidance_mode)})</div><div>{h(r.guidance_text)}</div>'
             + (audio_tag(g.wav_bytes) + f'<div class="muted">Gradium TTS voice {h(g.response.voice_id or "-")} · verification '
                f'{h(g.response.verification_status)} · request {h(g.response.request_id or "-")}</div>' if has_audio else
                f'<div class="muted">No spoken audio{" (" + h(g.response.verification_status) + ")" if g else ""}: '
                'the written guidance above applies.</div>') + "</div>",
             # F monitoring
             '<h3>Monitoring</h3><div class="card"><table><tr><th>Stage</th><th>Time (ms)</th></tr>'
             + "".join(f"<tr><td>{h(k)}</td><td>{v:.0f}</td></tr>" for k, v in r.timings_ms.items()) + "</table>"
             + (f'<div class="muted">Acoustic inference {ac.latency_ms:.0f} ms over {len(ac.segment_scores)} window(s).</div>' if ac.latency_ms else "")
             + "".join(f'<div class="muted">Notice: {h(n)}</div>' for n in r.notices)
             + "</div></div>"]
    return "".join(parts)


def load_scenarios(root: Path) -> list[dict]:
    return json.loads((root / "data" / "demo" / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
