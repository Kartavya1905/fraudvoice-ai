"""FraudVoice upload dashboard: a local web app.

Upload a call recording -> see the risk assessment.

  .venv/Scripts/python.exe app/server.py            # offline: voice check only, nothing leaves this computer
  .venv/Scripts/python.exe app/server.py --live     # also allows Gradium transcription, per upload, with consent

Binds to 127.0.0.1 only. Uploaded audio is kept in memory for the request and
never written to disk or cached. In --live mode the Gradium key is read from
.env / the environment, never sent to the browser, and each upload needs the
user's tick before its audio goes to Gradium. A credit budget caps the session.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Config, get_api_key, load_dotenv  # noqa: E402
from src.contracts import Mode, SourceType  # noqa: E402
from src.demo import load_scenarios  # noqa: E402
from src.gradium_client import LIVE_CONFIRMATION, GradiumService  # noqa: E402
from src.pipeline import FraudVoicePipeline  # noqa: E402
from src.report_view import render_report  # noqa: E402
from src.security import CreditBudget, GatewayError, grant_consent, user_message  # noqa: E402
from src.voice_detector import VoiceDetector  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 12 * 1024 * 1024


class App:
    def __init__(self, live: bool, budget: int) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.detector = VoiceDetector(Config(project_root=ROOT))
        self.detector.load()
        offline_cfg = Config(mode=Mode.OFFLINE, project_root=ROOT)
        self.offline = FraudVoicePipeline(offline_cfg, self.detector)
        self.live_pipe = None
        self.service = None
        self.live_note = "Offline mode: start the app with --live to allow Gradium transcription."
        if live:
            load_dotenv(ROOT / ".env")
            key = get_api_key()
            if not key:
                self.live_note = "Live mode not enabled: no GRADIUM_API_KEY in .env or the environment."
            else:
                cfg = Config(mode=Mode.LIVE, project_root=ROOT)
                self.service = GradiumService(cfg, key, CreditBudget(budget))
                try:
                    self.service.authorize_live(LIVE_CONFIRMATION)  # the owner started the app with --live
                    self.live_pipe = FraudVoicePipeline(cfg, self.detector, self.service)
                    self.live_note = ""
                except GatewayError as e:
                    self.live_note = f"Live mode not enabled: {user_message(e.code)}"
        self.scenarios = {s["id"]: s for s in load_scenarios(ROOT)}

    def run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout=180)

    def status(self) -> dict:
        b = self.service.budget if self.service else None
        return {"live": self.live_pipe is not None, "note": self.live_note,
                "detector": self.detector.status.value, "detector_reason": self.detector.unavailable_reason,
                "credits_used": round(b.spent) if b else 0, "credits_budget": round(b.limit) if b else 0,
                "samples": [{"id": s["id"], "title": s.get("title", s["id"])} for s in self.scenarios.values()]}

    def analyze_upload(self, data: bytes, stt: bool, tts: bool) -> dict:
        consent = grant_consent(SourceType.CUSTOM, stt=stt, tts=tts) if (stt or tts) else None
        use_live = self.live_pipe is not None and stt
        pipe = self.live_pipe if use_live else self.offline
        try:
            r = self.run(pipe.analyze(data, source=SourceType.CUSTOM, consent=consent, speak=use_live and tts))
        finally:
            pipe.reset_session()
        note = "sent to Gradium with your permission" if use_live else "analysed on this computer only"
        return {"html": render_report(r, title="Your recording", note=note), "verdict": r.assessment.caution_level.value}

    def analyze_sample(self, sid: str) -> dict:
        s = self.scenarios[sid]
        wav = (ROOT / f"artifacts/approved_demo_audio/scenario_{sid}.wav").read_bytes()
        r = self.run(self.offline.analyze(wav, source=SourceType.DEMO_CACHED, scenario_id=sid, mode="short"))
        return {"html": render_report(r, title=f"Sample call: {s.get('title', sid)}",
                                      note="transcript and spoken advice are saved Gradium results"),
                "verdict": r.assessment.caution_level.value}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "FraudVoice"
        sys_version = ""

        def log_message(self, fmt, *args):  # no request logging: paths only, never bodies
            sys.stderr.write(f"{self.command} {urlparse(self.path).path} {args[1] if len(args) > 1 else ''}\n")

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                             "media-src 'self' data: blob:; script-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/app.js":
                return self._send(200, (STATIC / "app.js").read_bytes(), "text/javascript; charset=utf-8")
            if path == "/api/status":
                return self._json(200, app.status())
            if path.startswith("/api/sample/"):
                sid = path.rsplit("/", 1)[-1]
                if sid not in app.scenarios:
                    return self._json(404, {"error": "Unknown sample."})
                try:
                    return self._json(200, app.analyze_sample(sid))
                except Exception as e:  # noqa: BLE001
                    return self._json(500, {"error": f"Analysis failed: {type(e).__name__}"})
            self._json(404, {"error": "Not found."})

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path != "/api/analyze":
                return self._json(404, {"error": "Not found."})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(413, {"error": "The file must be smaller than 12 MB."})
            data = self.rfile.read(n)
            q = parse_qs(u.query)
            stt, tts = q.get("stt") == ["1"], q.get("tts") == ["1"]
            try:
                return self._json(200, app.analyze_upload(data, stt, tts))
            except GatewayError as e:
                return self._json(400, {"error": user_message(e.code)})
            except Exception as e:  # noqa: BLE001 - sanitised: type only, never content
                name = type(e).__name__
                msg = str(e) if name == "AudioValidationError" else "Analysis failed."
                return self._json(400, {"error": msg[:200]})

    return Handler


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true", help="allow Gradium transcription (asks per upload)")
    p.add_argument("--budget", type=int, default=3000, help="Gradium credit cap for this session")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    app = App(a.live, a.budget)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app))
    print(f"FraudVoice dashboard: http://127.0.0.1:{a.port}  (live: {app.live_pipe is not None})", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
