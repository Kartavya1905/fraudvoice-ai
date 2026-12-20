"""Assemble FraudVoice_AI_Demo.mp4 (1920x1080, H.264 + AAC) from real notebook screenshots,
the Gradium narration (video/narration/*.wav) and the project's own demo audio.

Inputs (all local, nothing fetched):
  video/shots/*.jpg                       screenshots of the saved TensorTonic notebook
  video/narration/*.wav + narration_log   narration by a Gradium stock voice (make_narration.py)
  artifacts/approved_demo_audio/scenario_s4.wav            scenario 4 call (Gradium voice)
  artifacts/approved_demo_results/guidance_a0f2fc6033072185.wav   its spoken warning (Gradium voice)
No music is added (no licensed track available).

  .venv/Scripts/python.exe video/build_video.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio import resample  # noqa: E402

V = ROOT / "video"
SHOTS, FRAMES = V / "shots", V / "frames"
W, H, FPS, SR = 1920, 1080, 30, 48_000
BAR, AREA_H = 64, 872          # top label bar; screenshot area height (subtitles live below it)
T = 0.5                        # crossfade seconds
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"
BG, INK, MUTED, ACCENT = (14, 17, 23), (236, 239, 244), (150, 160, 175), (255, 184, 77)

# ---------------------------------------------------------------- audio
def read_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        if w.getnchannels() == 2:
            x = x.reshape(-1, 2).mean(axis=1)
        return resample(x, w.getframerate(), SR) if w.getframerate() != SR else x


def level(x: np.ndarray, rms_db: float) -> np.ndarray:
    voiced = x[np.abs(x) > 0.01]
    rms = float(np.sqrt(np.mean(voiced ** 2))) if len(voiced) else 1e-3
    y = x * (10 ** (rms_db / 20) / rms)
    return np.clip(y, -0.98, 0.98)


log = json.loads((V / "narration_log.json").read_text(encoding="utf-8"))
spec = json.loads((V / "narration.json").read_text(encoding="utf-8"))
text_of = {s["id"]: s["text"] for s in spec["segments"]}
narr = {s["id"]: level(read_wav(V / "narration" / f"{s['id']}.wav"), -19) for s in log["segments"]}
call = level(read_wav(ROOT / "artifacts/approved_demo_audio/scenario_s4.wav"), -21)
warn = level(read_wav(ROOT / "artifacts/approved_demo_results/guidance_a0f2fc6033072185.wav"), -20)
CALL_TEXT = ("Hello, this is the security team at your bank. We have seen unusual activity, so stay on the line "
             "and tell me the six-digit code we just texted you right away.")
WARN_TEXT = json.loads((ROOT / "artifacts/approved_demo_results/guidance_a0f2fc6033072185.json")
                       .read_text(encoding="utf-8"))["sanitized_text"]

# timeline: (kind, id, gap_before_s)
ORDER = [("n", "n01_intro", 0.8), ("n", "n02_pipeline", 0.5), ("n", "n03_call", 0.6), ("a", "call", 0.4),
         ("n", "n04_verdict", 0.7), ("n", "n05_guidance", 0.6), ("a", "warn", 0.4), ("n", "n06_verified", 0.7),
         ("n", "n07_contrast", 0.7), ("n", "n08_blind", 0.7), ("n", "n09_limits", 0.7), ("n", "n10_close", 0.8)]
import os
SHORT = bool(os.environ.get("SHORT"))
if SHORT:   # under 2 minutes: drop the verification, scenario-2 and limitations narration
    ORDER = [o for o in ORDER if o[1] not in ("n06_verified", "n07_contrast", "n09_limits")]
clips = {"call": call, "warn": warn, **narr}
t, events = 0.0, {}
for kind, cid, gap in ORDER:
    t += gap
    events[cid] = (t, t + len(clips[cid]) / SR)
    t = events[cid][1]
TOTAL = round(t + 2.2, 2)
mix = np.zeros(int(TOTAL * SR) + SR, dtype=np.float32)
for cid, (a, b) in events.items():
    i = int(a * SR)
    mix[i:i + len(clips[cid])] += clips[cid]
mix = np.clip(mix[: int(TOTAL * SR)], -0.98, 0.98)
with wave.open(str(V / "mix.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())

# ---------------------------------------------------------------- subtitles (ASS)
SPOKEN_TO_SHOWN = [("A U C of zero point nine nine", "AUC of 0.99"), ("ninety-five percent", "95%"),
                   ("thirty-four", "34"), ("All eight", "All 8"), ("twenty harmless", "20 harmless"),
                   ("twenty-four", "24"), ("scenario four", "scenario 4"), ("Scenario two", "Scenario 2")]


def shown(s: str) -> str:
    for a, b in SPOKEN_TO_SHOWN:
        s = s.replace(a, b)
    return s


def chunks(s: str, limit: int = 78) -> list[str]:
    words, out, cur = s.split(), [], ""
    for wd in words:
        if cur and len(cur) + 1 + len(wd) > limit:
            out.append(cur); cur = wd
        else:
            cur = f"{cur} {wd}".strip()
        if cur.endswith((".", "?", "!")) and len(cur) > limit * 0.45:
            out.append(cur); cur = ""
    if cur:
        out.append(cur)
    return out


def ts(x: float) -> str:
    h, r = divmod(x, 3600); m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


ass = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0", "",
       "[V4+ Styles]",
       "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
       "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
       "MarginV, Encoding",
       "Style: Narr,Segoe UI,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,80,80,34,1",
       "Style: Clip,Segoe UI,38,&H004DB8FF,&H004DB8FF,&H00000000,&H64000000,0,1,0,0,100,100,0,0,1,2,0,2,80,80,34,1",
       "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
for cid, (a, b) in events.items():
    if cid == "call":
        parts, style = chunks("Call (Gradium voice): " + CALL_TEXT, 86), "Clip"
    elif cid == "warn":
        parts, style = chunks("FraudVoice spoken warning (Gradium voice): " + WARN_TEXT, 86), "Clip"
    else:
        parts, style = chunks(shown(text_of[cid])), "Narr"
    total_c = sum(len(p) for p in parts)
    x = a
    for j, p in enumerate(parts):
        d = (b - a) * len(p) / total_c
        end = x + d + (0.3 if j == len(parts) - 1 else -0.02)
        ass.append(f"Dialogue: 0,{ts(x)},{ts(end)},{style},,0,0,0,,{p}")
        x += d
(V / "subs.ass").write_text("\n".join(ass) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- frames
FRAMES.mkdir(exist_ok=True)
f_label, f_small = ImageFont.truetype(FONT_B, 26), ImageFont.truetype(FONT, 24)


def frame(shot: str | None, label: str, boxes=(), out: str = "", max_k: float = 1.75, crop=None) -> Path:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 16), label, font=f_label, fill=INK)
    d.text((W - 40, 18), "FraudVoice AI · real TensorTonic notebook output", font=f_small, fill=MUTED, anchor="ra")
    if shot:
        s = Image.open(SHOTS / shot).convert("RGB")
        cx, cy = (crop[0], crop[1]) if crop else (0, 0)
        if crop:
            s = s.crop(crop)
        boxes = [(b0 - cx, b1 - cy, b2 - cx, b3 - cy) for (b0, b1, b2, b3) in boxes]
        k = min((W - 60) / s.width, AREA_H / s.height, max_k)
        s2 = s.resize((round(s.width * k), round(s.height * k)), Image.LANCZOS)
        x0, y0 = (W - s2.width) // 2, BAR + (AREA_H - s2.height) // 2
        img.paste(s2, (x0, y0))
        d.rectangle([x0 - 1, y0 - 1, x0 + s2.width, y0 + s2.height], outline=(60, 66, 78), width=2)
        for (bx0, by0, bx1, by1) in boxes:
            d.rounded_rectangle([x0 + bx0 * k - 8, y0 + by0 * k - 6, x0 + bx1 * k + 8, y0 + by1 * k + 6],
                                radius=8, outline=ACCENT, width=4)
    p = FRAMES / out
    img.save(p)
    return p


def card(title: str, sub: list[str], out: str) -> Path:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W // 2, 380), title, font=ImageFont.truetype(FONT_B, 104), fill=INK, anchor="mm")
    y = 500
    for i, line in enumerate(sub):
        d.text((W // 2, y), line, font=ImageFont.truetype(FONT_B if i == 0 else FONT, 46 if i == 0 else 34),
               fill=ACCENT if i == 0 else MUTED, anchor="mm")
        y += 72 if i == 0 else 56
    p = FRAMES / out
    img.save(p)
    return p


title = card("FraudVoice AI", ["Trust the conversation, not just the voice",
                                "Voice-scam detection built on Gradium speech-to-text and text-to-speech",
                                "Gradium × TensorTonic Voice Challenge"], "00_title.png")
close = card("FraudVoice AI", ["Trust the conversation, not just the voice",
                                "Run it: the TensorTonic notebook, Run All (offline, no key needed)",
                                "Built with Gradium STT + TTS  ·  @GradiumAI  ·  @TensorTonic"], "99_close.png")
F = {
    "header": frame("01_header.jpg", "How it works  ·  notebook introduction", (), "01.png", crop=(70, 92, 1440, 700)),
    "said": frame("04_s4_said_warning.jpg", "Scenario 4  ·  synthetic voice, suspicious request  ·  what was said",
                  [(77, 92, 1082, 112)], "02.png", crop=(60, 52, 1100, 166)),
    "warn": frame("04_s4_said_warning.jpg", "Scenario 4  ·  spoken warning, checked by listening back",
                  [(77, 202, 1468, 240), (77, 258, 757, 276)], "04.png", crop=(60, 52, 1480, 480)),
    "summary": frame("05_summary.jpg", "All eight demo scenarios  ·  guidance round-trip check",
                     [(536, 100, 805, 120), (536, 137, 845, 412)], "05.png", crop=(60, 95, 1480, 490)),
    "s2": frame("04b_s2_card.jpg", "Scenario 2  ·  synthetic voice, legitimate content",
                [(77, 129, 199, 148), (89, 221, 482, 240), (77, 478, 199, 497)], "06.png", crop=(60, 40, 1000, 540)),
    "detector": frame("01b_detector_chart.png", "Section 7  ·  the AI-voice detector trained for this project (held-out test)",
                      [], "01b.png", max_k=1.75),
    "blind1": frame("06b_blind_chart.png", "Section 7b  ·  blind end-to-end test: 34 recordings, verdict by true content",
                    [], "07.png", max_k=1.95),
    "blind2": frame("07_blind_output.jpg", "Section 7b  ·  blind test results",
                    [(77, 237, 716, 256), (77, 292, 527, 310)], "08.png", crop=(60, 225, 1480, 690)),
    "limits": frame("08_limits.jpg", "Section 10  ·  limitations and responsible use", [], "09.png", crop=(70, 345, 1490, 632)),
}
# scenario 4 card as one tall image (two consecutive screen captures), shown as a slow scroll
top = Image.open(SHOTS / "02_s4_verdict.jpg").convert("RGB")
bot = Image.open(SHOTS / "03_s4_evidence.jpg").convert("RGB")
# "3 · Recording quality" sits at y=726 in the first capture and y=65 in the second (offset 661)
tall = Image.new("RGB", (top.width, (714 - 40) + (773 - 53)), (0, 0, 0))
tall.paste(top.crop((0, 40, top.width, 714)), (0, 0))
tall.paste(bot.crop((0, 53, bot.width, 773)), (0, 714 - 40))
tall = tall.crop((50, 0, 1150, tall.height))
k = 1.6
tall = tall.resize((round(tall.width * k), round(tall.height * k)), Image.LANCZOS)
tall.save(FRAMES / "03_tall.png")
scroll_bg = frame(None, "Scenario 4  ·  verdict, scam tactics, AI-voice score and timestamped evidence", (), "03_bg.png")

# visuals: (frame or "scroll", start, end)
e = events
vis = [] if SHORT else [
    (title, 0.0, e["n01_intro"][0] + 4.2),
    (F["header"], e["n01_intro"][0] + 4.2, e["n02_pipeline"][0] + 6.0),
    (F["detector"], e["n02_pipeline"][0] + 6.0, e["n03_call"][0] - 0.3),
    (F["said"], e["n03_call"][0] - 0.3, e["n04_verdict"][0] - 0.3),
    ("scroll", e["n04_verdict"][0] - 0.3, e["n05_guidance"][0] - 0.3),
    (F["warn"], e["n05_guidance"][0] - 0.3, e["n06_verified"][0] - 0.3),
    (F["summary"], e["n06_verified"][0] - 0.3, e["n07_contrast"][0] - 0.3),
    (F["s2"], e["n07_contrast"][0] - 0.3, e["n08_blind"][0] - 0.3),
    (F["blind1"], e["n08_blind"][0] - 0.3, e["n08_blind"][0] + 9.0),
    (F["blind2"], e["n08_blind"][0] + 9.0, e["n09_limits"][0] - 0.3),
    (F["limits"], e["n09_limits"][0] - 0.3, e["n10_close"][0] - 0.4),
    (close, e["n10_close"][0] - 0.4, TOTAL),
]
if SHORT:
    vis = [
        (title, 0.0, e["n01_intro"][0] + 4.2),
        (F["header"], e["n01_intro"][0] + 4.2, e["n02_pipeline"][0] + 6.0),
        (F["detector"], e["n02_pipeline"][0] + 6.0, e["n03_call"][0] - 0.3),
        (F["said"], e["n03_call"][0] - 0.3, e["n04_verdict"][0] - 0.3),
        ("scroll", e["n04_verdict"][0] - 0.3, e["n05_guidance"][0] - 0.3),
        (F["warn"], e["n05_guidance"][0] - 0.3, e["n08_blind"][0] - 0.3),
        (F["blind1"], e["n08_blind"][0] - 0.3, e["n08_blind"][0] + 9.0),
        (F["blind2"], e["n08_blind"][0] + 9.0, e["n10_close"][0] - 0.4),
        (close, e["n10_close"][0] - 0.4, TOTAL),
    ]
inputs, filters, labels = [], [], []
for i, (src, a, b) in enumerate(vis):
    dur = (b - a) + (T if i < len(vis) - 1 else 0)
    if src == "scroll":
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(FRAMES / "03_bg.png"),
                   "-loop", "1", "-t", f"{dur:.3f}", "-i", str(FRAMES / "03_tall.png")]
        bi, ti = len(inputs) // 6 - 2, len(inputs) // 6 - 1
        maxy = tall.height - AREA_H
        hold = 2.0
        filters.append(f"[{bi}:v]fps={FPS},format=yuv420p[sb{i}];"
                       f"[{ti}:v]fps={FPS},crop=w={tall.width}:h={AREA_H}:x=0:"
                       f"y='min({maxy},max(0,{maxy}*(t-{hold})/({dur - 2 * hold - T:.3f})))'[st{i}];"
                       f"[sb{i}][st{i}]overlay=x={(W - tall.width) // 2}:y={BAR},format=yuv420p,setsar=1[v{i}]")
    else:
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(src)]
        idx = len(inputs) // 6 - 1
        filters.append(f"[{idx}:v]fps={FPS},format=yuv420p,setsar=1[v{i}]")
    labels.append(f"v{i}")
acc = labels[0]
for i in range(1, len(vis)):
    out = f"x{i}"
    filters.append(f"[{acc}][{labels[i]}]xfade=transition=fade:duration={T}:offset={vis[i][1]:.3f}[{out}]")
    acc = out
filters.append(f"[{acc}]subtitles=subs.ass,fade=t=in:st=0:d=0.6,fade=t=out:st={TOTAL - 0.8:.2f}:d=0.8[vout]")
n_in = len(inputs) // 6
cmd = (["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + inputs +
       ["-i", "mix.wav", "-filter_complex", ";".join(filters), "-map", "[vout]", "-map", f"{n_in}:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-t", f"{TOTAL:.2f}", "-movflags", "+faststart", "FraudVoice_AI_Demo.mp4"])
print("total seconds", TOTAL, "| visuals", len(vis))
r = subprocess.run(cmd, cwd=V)
json.dump({"total_s": TOTAL, "events": events, "visuals": [(str(s) if s != "scroll" else s, a, b) for s, a, b in vis]},
          open(V / "timeline.json", "w"), indent=1)
sys.exit(r.returncode)
