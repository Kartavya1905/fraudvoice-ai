"""Gradium client tests. All use a MOCK client (no network) except the one
marked `live`, which runs only with FRAUDVOICE_LIVE_TESTS=1."""
import asyncio
import os
from dataclasses import dataclass, field

import numpy as np
import pytest

from src.config import Config, Secret
from src.contracts import ErrorCode, Mode, ResultOrigin, SourceType, Status
from src.gradium_client import (LIVE_CONFIRMATION, ArtifactCache, GradiumService, first_english_voice,
                                normalize_voices)
from src.security import CreditBudget, GatewayError, grant_consent

FAKE = Secret("gd_TESTONLY_not_a_real_key_1234567890")
PCM = np.zeros(24_000 * 2, dtype=np.int16)


@dataclass
class Seg:
    text: str
    start_s: float
    stop_s: float


@dataclass
class TTSRes:
    raw_data: bytes = b"RIFF....WAVEfake"
    sample_rate: int = 48_000
    request_id: str = "req-tts-1"


@dataclass
class STTRes:
    text: str = "please call your bank"
    text_with_timestamps: list = field(default_factory=lambda: [Seg("please", 0.1, 0.4), Seg("call", 0.5, 0.7)])
    request_id: str = "req-stt-1"


class FakeClient:
    def __init__(self, failures=(), tts_result=None, stt_result=None, delay=0.0):
        self.failures = list(failures)
        self.calls = []
        self.tts_result = tts_result or TTSRes()
        self.stt_result = stt_result or STTRes()
        self.delay = delay

    async def _maybe_fail(self, name):
        self.calls.append(name)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failures:
            raise self.failures.pop(0)

    async def tts(self, setup, text):
        await self._maybe_fail("tts")
        assert setup["output_format"] == "wav"
        return self.tts_result

    async def stt(self, setup, audio, sample_rate=None):
        await self._maybe_fail("stt")
        assert sample_rate == 24_000 and audio.dtype == np.int16
        return self.stt_result

    async def voice_get(self, voice_uid=None, include_catalog=False):
        await self._maybe_fail("voices")
        if not include_catalog:
            return []
        return {"default": [{"uid": "frVoice1", "name": "Elise", "language": "fr"},
                            {"uid": "enVoice1", "name": "Emma", "language": "en"}]}

    async def credits(self):
        await self._maybe_fail("credits")
        return {"remaining_credits": 120000, "allocated_credits": 120000, "plan": "free"}


async def no_sleep(_):
    return None


def make(mode=Mode.LIVE, key=FAKE, client=None, budget=5000, authorize=True, timeout=None):
    cfg = Config(mode=mode)
    if timeout is not None:
        from dataclasses import replace
        cfg = replace(cfg, gradium=replace(cfg.gradium, request_timeout_s=timeout))
    fake = client or FakeClient()
    svc = GradiumService(cfg, key, CreditBudget(budget), client_factory=lambda url, k: fake, sleep=no_sleep)
    if authorize and mode is not Mode.OFFLINE:
        svc.authorize_live(LIVE_CONFIRMATION)
    return svc, fake


async def test_tts_success_is_labelled_live():
    svc, fake = make()
    out = await svc.tts("Hang up and call back on a number you trust.", "enVoice1", source=SourceType.DEMO_LIVE)
    r = out.response
    assert r.generation_status is Status.AVAILABLE and r.origin is ResultOrigin.LIVE
    assert r.request_id == "req-tts-1" and r.estimated_credits == len("Hang up and call back on a number you trust.")
    assert out.wav_bytes and svc.budget.spent == r.estimated_credits


async def test_stt_success_maps_segments():
    svc, _ = make()
    tr = await svc.stt(PCM, source=SourceType.DEMO_LIVE)
    assert tr.status is Status.AVAILABLE and tr.origin is ResultOrigin.LIVE
    assert tr.transcript == "please call your bank" and tr.segments[0].start_s == 0.1
    assert tr.estimated_credits == 4  # 2 s * 2 credits/s


async def test_offline_mode_makes_no_network_calls():
    svc, fake = make(mode=Mode.OFFLINE)
    out = await svc.tts("hello there", "enVoice1", source=SourceType.DEMO_LIVE)
    tr = await svc.stt(PCM, source=SourceType.DEMO_LIVE)
    assert out.response.error_code is ErrorCode.LIVE_NOT_AUTHORIZED and tr.status is Status.UNAVAILABLE
    assert svc.request_count == 0 and fake.calls == []
    with pytest.raises(GatewayError):
        svc.authorize_live(LIVE_CONFIRMATION)


async def test_live_requires_exact_authorisation():
    svc, fake = make(authorize=False)
    with pytest.raises(GatewayError):
        svc.authorize_live("yes")
    out = await svc.tts("hello there", "enVoice1", source=SourceType.DEMO_LIVE)
    assert out.response.error_code is ErrorCode.LIVE_NOT_AUTHORIZED and fake.calls == []


async def test_missing_key_unavailable():
    svc, fake = make(key=None)
    tr = await svc.stt(PCM, source=SourceType.DEMO_LIVE)
    assert tr.status is Status.UNAVAILABLE and tr.error_code is ErrorCode.MISSING_API_KEY and fake.calls == []


async def test_auth_failure_not_retried_and_no_leak():
    err = Exception(f"Websocket connection error: invalid api key {FAKE.reveal()} (1008)")
    svc, fake = make(client=FakeClient(failures=[err]))
    out = await svc.tts("hello there", "enVoice1", source=SourceType.DEMO_LIVE)
    assert out.response.error_code is ErrorCode.AUTH_FAILED and fake.calls == ["tts"]
    assert FAKE.reveal() not in repr(out.response) and FAKE.reveal() not in str(svc.audit.events)


async def test_transient_errors_retried_then_succeed():
    svc, fake = make(client=FakeClient(failures=[ConnectionResetError(), asyncio.TimeoutError()]))
    tr = await svc.stt(PCM, source=SourceType.DEMO_LIVE)
    assert tr.status is Status.AVAILABLE and fake.calls == ["stt"] * 3
    assert [e.status for e in svc.audit.events] == [Status.FAILED, Status.FAILED, Status.AVAILABLE]


async def test_retries_are_bounded():
    svc, fake = make(client=FakeClient(failures=[ConnectionResetError()] * 10))
    tr = await svc.stt(PCM, source=SourceType.DEMO_LIVE)
    assert tr.status is Status.FAILED and tr.error_code is ErrorCode.NETWORK_ERROR and len(fake.calls) == 3


async def test_timeout_enforced():
    svc, fake = make(client=FakeClient(delay=0.5), timeout=0.05)
    tr = await svc.stt(PCM, source=SourceType.DEMO_LIVE)
    assert tr.error_code is ErrorCode.TIMEOUT and len(fake.calls) == 3


async def test_rate_limit_classified():
    class R(Exception):
        status = 429
    svc, _ = make(client=FakeClient(failures=[R()] * 3))
    out = await svc.tts("hello there", "enVoice1", source=SourceType.DEMO_LIVE)
    assert out.response.error_code is ErrorCode.RATE_LIMITED


async def test_budget_blocks_before_sending():
    svc, fake = make(budget=10)
    out = await svc.tts("this sentence is longer than ten characters", "enVoice1", source=SourceType.DEMO_LIVE)
    assert out.response.error_code is ErrorCode.BUDGET_EXCEEDED and fake.calls == []


async def test_custom_audio_requires_consent():
    svc, fake = make()
    tr = await svc.stt(PCM, source=SourceType.CUSTOM)
    assert tr.error_code is ErrorCode.CONSENT_REQUIRED and fake.calls == []
    tr = await svc.stt(PCM, source=SourceType.CUSTOM, consent=grant_consent(SourceType.CUSTOM, stt=True, tts=False))
    assert tr.status is Status.AVAILABLE


async def test_sensitive_text_refused_for_guidance_allowed_for_eval():
    svc, fake = make()
    bad = await svc.tts("Your code is 839201", "enVoice1", source=SourceType.DEMO_LIVE)
    assert bad.response.error_code is ErrorCode.UNSAFE_TEXT and fake.calls == []
    misuse = await svc.tts("Your code is 839201", "enVoice1", source=SourceType.DEMO_LIVE,
                           allow_sensitive_eval_text=True)
    assert misuse.response.error_code is ErrorCode.UNSAFE_TEXT
    ok = await svc.tts("Invoice #INV-2026-00417, total $40.70.", "enVoice1", source=SourceType.EVALUATION,
                       allow_sensitive_eval_text=True)
    assert ok.response.generation_status is Status.AVAILABLE


async def test_text_and_voice_limits():
    svc, fake = make()
    assert (await svc.tts("x" * 601, "enVoice1", source=SourceType.DEMO_LIVE)).response.error_code is ErrorCode.INVALID_INPUT
    assert (await svc.tts("", "enVoice1", source=SourceType.DEMO_LIVE)).response.error_code is ErrorCode.INVALID_INPUT
    assert (await svc.tts("hi there", "../../x", source=SourceType.DEMO_LIVE)).response.error_code is ErrorCode.INVALID_INPUT
    assert fake.calls == []


async def test_stt_input_validation_and_empty_result():
    svc, fake = make()
    assert (await svc.stt(np.zeros(100, dtype=np.float32), source=SourceType.DEMO_LIVE)).error_code is ErrorCode.INVALID_INPUT
    svc2, _ = make(client=FakeClient(stt_result=STTRes(text="", text_with_timestamps=[])))
    tr = await svc2.stt(PCM, source=SourceType.DEMO_LIVE)
    assert tr.status is Status.INSUFFICIENT_EVIDENCE and tr.error_code is ErrorCode.EMPTY_RESULT


async def test_voices_and_credits():
    svc, _ = make()
    voices = await svc.list_voices()
    assert first_english_voice(voices)["uid"] == "enVoice1"
    assert await svc.credits() == {"remaining_credits": 120000.0, "allocated_credits": 120000.0}
    assert normalize_voices([{"uid": "a", "name": "A"}, {"name": "no uid"}, "junk"]) == [
        {"uid": "a", "name": "A", "language": "", "category": ""}]


async def test_cache_roundtrip_labels_cached_and_refuses_custom(tmp_path):
    svc, _ = make()
    out = await svc.tts("Hang up and call back.", "enVoice1", source=SourceType.DEMO_LIVE)
    cache = ArtifactCache(tmp_path)
    key = ArtifactCache.key("tts", voice="enVoice1", text="Hang up and call back.")
    cache.save_tts(key, out, SourceType.DEMO_LIVE)
    loaded = cache.load_tts(key)
    assert loaded.response.origin is ResultOrigin.CACHED and loaded.wav_bytes == out.wav_bytes
    assert loaded.response.request_id == "req-tts-1" and loaded.response.estimated_credits == 0
    with pytest.raises(GatewayError):
        cache.save_tts(key, out, SourceType.CUSTOM)
    assert cache.load_tts("tts_missing").response.error_code is ErrorCode.CACHE_MISS
    (tmp_path / f"{key}.wav").write_bytes(b"tampered")
    assert cache.load_tts(key).response.error_code is ErrorCode.CACHE_MISS
    tr = await svc.stt(PCM, source=SourceType.DEMO_LIVE)
    cache.save_transcript("stt_x", tr, SourceType.EVALUATION)
    back = cache.load_transcript("stt_x")
    assert back.origin is ResultOrigin.CACHED and back.transcript == tr.transcript and back.segments == tr.segments


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("FRAUDVOICE_LIVE_TESTS") != "1", reason="live Gradium test not authorised")
async def test_live_roundtrip():  # pragma: no cover - uses real credits (~200)
    from src.config import get_api_key
    svc = GradiumService(Config(mode=Mode.LIVE), get_api_key(), CreditBudget(500))
    svc.authorize_live(LIVE_CONFIRMATION)
    voice = first_english_voice(await svc.list_voices())
    out = await svc.tts("This is a short test.", voice["uid"], source=SourceType.DEMO_LIVE)
    assert out.response.generation_status is Status.AVAILABLE
