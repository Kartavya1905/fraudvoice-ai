"""Pre-submission checks for FraudVoice_TensorTonic.ipynb.

1. valid nbformat, no stored outputs, size limit
2. secret / personal-data scan of every cell (key patterns, emails, local user paths)
3. clean-kernel execution with GRADIUM_API_KEY removed from the environment:
   no errors, zero network attempts, asset integrity OK, frozen-rule hashes match,
   every demo decision equals the recorded live run, charts rendered
Run: .venv/Scripts/python.exe scripts/verify_submission.py
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "FraudVoice_TensorTonic.ipynb"
MAX_MB = 20
SECRET = re.compile(r"gsk_[A-Za-z0-9]{20,}|gd_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|x-api-key\s*[:=]\s*['\"][^'\"]{8,}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
ALLOWED_EMAILS = {"a@b.com", "attacker@example.com"}   # fake examples in redaction self-checks
LOCAL_PATH = re.compile(r"[A-Za-z]:\\\\?Users\\\\?\w+|/home/\w+|/Users/\w+")

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")


def main() -> int:
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    size = NB.stat().st_size / 1e6
    check("nbformat valid", True)
    check(f"size <= {MAX_MB} MB", size <= MAX_MB, f"{size:.2f} MB")
    check("no stored outputs", all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"))
    text_cells = [c.source for c in nb.cells if not c.source.startswith("ASSETS_SHA256")]
    joined = "\n".join(text_cells)
    check("no key-like secrets", not SECRET.search(joined), ", ".join(SECRET.findall(joined))[:80])
    emails = set(EMAIL.findall(joined)) - ALLOWED_EMAILS
    emails = {e for e in emails if not e.endswith((".py", ".json", ".wav"))}
    check("no e-mail addresses", not emails, ", ".join(sorted(emails))[:120])
    check("no local user paths", not LOCAL_PATH.search(joined), (LOCAL_PATH.search(joined) or [""])[0])

    env = {k: v for k, v in os.environ.items() if k not in ("GRADIUM_API_KEY",)}
    run_dir = Path(tempfile.mkdtemp(prefix="fv_verify_"))
    old_env = dict(os.environ)
    os.environ.clear(); os.environ.update(env)
    try:
        t = time.time()
        client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(run_dir)}})
        try:
            client.execute()
            check("clean-kernel Run All, no key", True, f"{time.time() - t:.1f} s")
        except Exception as e:  # noqa: BLE001
            check("clean-kernel Run All, no key", False, f"{type(e).__name__}: {str(e)[:300]}")
            return 1
    finally:
        os.environ.clear(); os.environ.update(old_env)
    out = ""
    charts = 0
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.output_type == "stream":
                out += o.text
            elif o.output_type in ("display_data", "execute_result"):
                d = o.get("data", {})
                out += d.get("text/html", "") + d.get("text/markdown", "")
                charts += "image/png" in d
    check("asset integrity", "integrity OK" in out)
    check("zero network attempts offline", "network attempts in offline mode: 0" in out)
    check("frozen rules unchanged", out.count("frozen before the test run -> True") == 2)
    check("demo decisions match live run", "<td>NO</td>" not in out and out.count("<td>yes</td>") == 8)
    check("origin labels shown", "CACHED" in out and "LOCAL" in out)
    check("charts rendered", charts == 5, str(charts))
    check("no key in outputs", not SECRET.search(out))
    shutil.rmtree(run_dir, ignore_errors=True)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
