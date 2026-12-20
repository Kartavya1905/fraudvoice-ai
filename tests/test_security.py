import asyncio
import os
import threading

import pytest

from src.contracts import AuditEvent, ErrorCode, SourceType, Status
from src.security import (AnalysisSlot, AuditLog, CreditBudget, GatewayError, SecureTempDir, classify_exception,
                          cleanup_all_temp_dirs, estimate_stt_credits, estimate_tts_credits, grant_consent,
                          redact_text, require_consent, resolve_safe_path, safe_html, user_message)

FAKE = "gd_TESTONLY_not_a_real_key_1234567890"


@pytest.mark.parametrize("text,leak", [
    (f"my key is {FAKE}", FAKE),
    ("email me at jane.doe@example.com", "jane.doe@example.com"),
    ("call 555-123-4567 now", "555-123-4567"),
    ("card 4111 1111 1111 1111", "4111 1111 1111 1111"),
    ("the code is 839201", "839201"),
    ("go to https://pay-now.example/login", "pay-now.example"),
])
def test_redaction_removes_sensitive(text, leak):
    assert leak not in redact_text(text)


def test_redaction_keeps_ordinary_text():
    t = "Meet me at 8 on Friday, table for 2."
    assert redact_text(t) == t


def test_safe_html_escapes():
    assert safe_html('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    assert safe_html(None) == ""


class _Resp(Exception):
    def __init__(self, status):
        super().__init__(f"status {status} key={FAKE}")
        self.status = status


@pytest.mark.parametrize("exc,code", [
    (asyncio.TimeoutError(), ErrorCode.TIMEOUT),
    (_Resp(401), ErrorCode.AUTH_FAILED),
    (_Resp(402), ErrorCode.INSUFFICIENT_CREDITS),
    (_Resp(429), ErrorCode.RATE_LIMITED),
    (_Resp(503), ErrorCode.SERVICE_ERROR),
    (Exception("Websocket connection error: invalid api key (1008)"), ErrorCode.AUTH_FAILED),
    (Exception("WebSocket closed (code 1008): concurrency limit exceeded"), ErrorCode.RATE_LIMITED),
    (Exception("WebSocket closed (code 1011): internal error"), ErrorCode.SERVICE_ERROR),
    (ConnectionResetError(), ErrorCode.NETWORK_ERROR),
    (RuntimeError("weird"), ErrorCode.UNKNOWN),
])
def test_exception_classification(exc, code):
    c = classify_exception(exc)
    assert c is code
    assert FAKE not in user_message(c)


def test_consent_required_for_custom_only():
    require_consent(None, SourceType.DEMO_LIVE, stt=True)        # project-owned demo: allowed
    with pytest.raises(GatewayError) as e:
        require_consent(None, SourceType.CUSTOM, stt=True)
    assert e.value.code is ErrorCode.CONSENT_REQUIRED
    stt_only = grant_consent(SourceType.CUSTOM, stt=True, tts=False)
    require_consent(stt_only, SourceType.CUSTOM, stt=True)
    with pytest.raises(GatewayError):
        require_consent(stt_only, SourceType.CUSTOM, tts=True)
    wrong_source = grant_consent(SourceType.DEMO_LIVE, stt=True, tts=True)
    with pytest.raises(GatewayError):
        require_consent(wrong_source, SourceType.CUSTOM, stt=True)


def test_budget_blocks_overspend():
    b = CreditBudget(100)
    b.reserve(60)
    with pytest.raises(GatewayError) as e:
        b.reserve(50)
    assert e.value.code is ErrorCode.BUDGET_EXCEEDED and b.spent == 60
    b.refund(60)
    assert b.remaining == 100
    with pytest.raises(ValueError):
        b.reserve(float("nan"))


def test_credit_estimates():
    assert estimate_tts_credits("hello") == 5
    assert estimate_stt_credits(10.2) == 21


def test_audit_event_has_no_free_text():
    log = AuditLog()
    ev = log.record("gradium", "tts", Status.AVAILABLE, 12.3, 5)
    assert set(ev.to_dict()) == {"event_id", "timestamp", "component", "stage", "status", "duration_ms",
                                 "estimated_credits", "error_category"}
    with pytest.raises(ValueError):
        AuditEvent("x", "t", "please read my transcript aloud", "tts", Status.FAILED, 1.0)


@pytest.mark.parametrize("bad", ["../x", "..", "/abs", "C:\\x", "a/../../x", "a\x00b", "", "x" * 300])
def test_safe_path_rejects(tmp_path, bad):
    with pytest.raises(GatewayError):
        resolve_safe_path(tmp_path, bad)


def test_safe_path_accepts_nested(tmp_path):
    assert resolve_safe_path(tmp_path, "demo/a.wav") == (tmp_path / "demo" / "a.wav").resolve()


def test_temp_dir_cleaned_on_success_and_failure():
    with SecureTempDir() as t:
        f = t.write_bytes(b"abc", ".wav")
        p = t.path
        assert f.read_bytes() == b"abc" and f.parent == p
    assert not p.exists()
    with pytest.raises(RuntimeError):
        with SecureTempDir() as t:
            p2 = t.path
            t.write_bytes(b"x", ".wav")
            raise RuntimeError("boom")
    assert not p2.exists()
    with SecureTempDir() as t:
        with pytest.raises(GatewayError):
            t.write_bytes(b"x", "/../evil")


def test_cleanup_all_temp_dirs():
    t = SecureTempDir().__enter__()
    p = t.path
    assert cleanup_all_temp_dirs() >= 1 and not os.path.exists(p)


def test_concurrency_limit():
    slot = AnalysisSlot(1)
    with slot:
        with pytest.raises(GatewayError) as e:
            with slot:
                pass
        assert e.value.code is ErrorCode.BUSY
    with slot:
        pass
