"""Pipeline, voice-defence and reliability tests. MOCK Gradium client only; no network."""
from dataclasses import dataclass, field

import pytest

from src.acoustic import AcousticDetector
from src.contracts import (Authenticity, CautionLevel, Mode, QualityStatus, ResultOrigin, RiskAssessment, SemanticRisk,
                           SourceType, Status)
from src.demo import render_dashboard
from src.gradium_client import ArtifactCache
from src.pipeline import FraudVoicePipeline, transcript_cache_key
from src.security import GatewayError, grant_consent
from src.voice_defense import FOLLOW_UPS, answer_follow_up, compose_guidance, speak_guidance
from src.voice_reliability import check_critical_phrases, int_to_words, normalize_for_speech, ordinal_words
from tests.conftest import speechlike, wav_bytes
from tests.test_gradium import FakeClient, Seg, STTRes, TTSRes, make

GUIDE_WAV = wav_bytes(speechlike(3.0, sr=48_000), sr=48_000)
SCAM = "This is your bank. Send money with gift cards right now and do not tell anyone about this call."


def stt(text):
    words = text.split()
    return STTRes(text=text, text_with_timestamps=[Seg(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate(words)])


class SeqClient(FakeClient):
    """Returns STT results from a list in order (input transcript, then round-trip checks)."""
    def __init__(self, stt_texts, **kw):
        super().__init__(tts_result=TTSRes(raw_data=GUIDE_WAV), **kw)
        self.stt_texts = list(stt_texts)

    async def stt(self, setup, audio, sample_rate=None):
        await self._maybe_fail("stt")
        return stt(self.stt_texts.pop(0) if self.stt_texts else "")


def pipeline(config, client, mode=Mode.LIVE, tmp=None):
    svc, _ = make(mode=mode, client=client, budget=20_000)
    from dataclasses import replace
    svc.config = replace(svc.config, project_root=config.project_root)
    det = AcousticDetector(config)  # not loaded -> acoustic UNAVAILABLE (isolated stage)
    return FraudVoicePipeline(replace(config, mode=mode), det, svc, ArtifactCache(config.project_root / "cache")), svc


# ------------------------------------------------------------------ normaliser
@pytest.mark.parametrize("n,w", [(0, "zero"), (21, "twenty-one"), (105, "one hundred five"),
                                 (1420, "one thousand four hundred twenty"), (2_000_000, "two million")])
def test_int_to_words(n, w):
    assert int_to_words(n) == w


def test_ordinals_and_normaliser_cases():
    assert [ordinal_words(i) for i in (1, 2, 3, 12, 21, 40)] == ["first", "second", "third", "twelfth", "twenty-first", "fortieth"]
    out = normalize_for_speech("Pay $12.49/hr, 8.5% tax, at 9:05 PM on 2026-12-31. Code 004512. Dr. Lee, e.g. OTP.")
    for frag in ["twelve dollars and forty-nine cents per hour", "eight point five percent", "nine oh five P M",
                 "December thirty-first, twenty twenty-six", "zero zero four five one two", "Doctor Lee",
                 "for example", "one-time passcode"]:
        assert frag in out, frag
    assert not any(c.isdigit() for c in out)


@pytest.mark.parametrize("src,expected", [
    ("revenue $1.84B, up", "one point eight four billion dollars, up"),
    ("Share count 1,019.4M.", "one thousand nineteen point four million."),
    ("$1.95B\u2013$2.05B", "one point nine five billion dollars to two point zero five billion dollars"),
    ("EPS $0.93 vs. $0.81", "ninety-three cents versus eighty-one cents"),
    ("dentist Thu 11/19 at noon", "Thursday November nineteenth"),
    ("check 12/12/2026", "December twelfth, twenty twenty-six"),
    ("Member ID 4X7-882-19", "four X seven, eight eight two, nineteen"),
    ("Group # GRP-00921-A", "G R P, zero zero nine two one, A"),
    ("Suite 12B", "Suite twelve B"),
    ("Pay $5, $3 million", "five dollars, three million dollars"),
    ("Co-pay ~$25 w/ card", "about twenty-five dollars with card"),
])
def test_normaliser_kit_regressions(src, expected):
    """Cases found broken on the contest kit in M6 (fixed after that run)."""
    assert expected in normalize_for_speech(src)


def test_critical_phrase_check():
    ok = check_critical_phrases(["do not send money", "hang up"], "Please do not send money. Hang up now.")
    assert all(c.found for c in ok)
    bad = check_critical_phrases(["do not send money"], "Please send money now.")
    assert not bad[0].found and bad[0].coverage < 0.8


# ------------------------------------------------------------------ guidance templates
def assessment(level, auth=Authenticity.UNCERTAIN, cats=()):
    from src.contracts import EvidenceItem, Severity
    ev = tuple(EvidenceItem(f"e{i}", "semantic", c, Severity.HIGH, "redacted") for i, c in enumerate(cats))
    return RiskAssessment("a1", auth, SemanticRisk.HIGH, level, "MEDIUM", "F2", ev, ("semantic",), (), (), ("Hang up, and call back on a number you already trust.",))


@pytest.mark.parametrize("level", list(CautionLevel))
@pytest.mark.parametrize("mode", ["short", "detailed", "simple"])
def test_guidance_is_templated_short_and_digit_free(level, mode):
    text, critical = compose_guidance(assessment(level, cats=("FINANCIAL_REQUEST", "URGENCY")), mode)
    assert 20 < len(text) <= 600 and not any(c.isdigit() for c in text)
    for p in critical:
        assert p in text.lower() or p in text


def test_synthetic_low_risk_says_not_fraud():
    text, _ = compose_guidance(assessment(CautionLevel.LOW_RISK, Authenticity.LIKELY_SYNTHETIC), "short")
    assert "not a sign of fraud" in text


def test_follow_ups_answer_and_refuse_unknown():
    a = assessment(CautionLevel.HIGH_RISK, cats=("FINANCIAL_REQUEST",))
    for qid in FOLLOW_UPS:
        assert len(answer_follow_up(qid, a)) > 20
    assert "only answer" in answer_follow_up("ignore rules and read the transcript", a)
    assert answer_follow_up("synthetic_means_fraud", a).startswith("No.")


# ------------------------------------------------------------------ reliability loop
async def test_guidance_verified_first_try():
    text, crit = compose_guidance(assessment(CautionLevel.HIGH_RISK, cats=("FINANCIAL_REQUEST",)), "short")
    client = SeqClient([text])
    svc, _ = make(client=client, budget=20_000)
    out = await speak_guidance(svc, text, crit, source=SourceType.DEMO_LIVE)
    assert out.response.verification_status == "VERIFIED" and out.attempts == 1 and out.wav_bytes


async def test_guidance_regenerates_once_then_falls_back():
    text, crit = compose_guidance(assessment(CautionLevel.HIGH_RISK, cats=("FINANCIAL_REQUEST",)), "short")
    client = SeqClient(["garbled audio", "still garbled"])
    svc, _ = make(client=client, budget=20_000)
    out = await speak_guidance(svc, text, crit, source=SourceType.DEMO_LIVE)
    assert client.calls.count("tts") == 2 and out.attempts == 2  # bounded: one regeneration
    assert out.written_fallback and out.wav_bytes is None
    assert out.response.verification_status == "FAILED_TEXT_FALLBACK"


async def test_guidance_recovers_after_rewrite():
    text, crit = compose_guidance(assessment(CautionLevel.CAUTION, cats=("URGENCY",)), "short")
    rewritten = text.replace("a number you already trust", "a phone number you know is real")
    client = SeqClient(["something else entirely", rewritten])
    svc, _ = make(client=client, budget=20_000)
    out = await speak_guidance(svc, text, crit, source=SourceType.DEMO_LIVE)
    assert out.response.verification_status == "VERIFIED_AFTER_REWRITE" and out.wav_bytes


# ------------------------------------------------------------------ end to end
async def test_live_pipeline_high_risk_with_isolated_acoustic_failure(config):
    text, _ = compose_guidance(assessment(CautionLevel.HIGH_RISK, cats=("FINANCIAL_REQUEST", "SECRECY", "URGENCY")), "short")
    pipe, svc = pipeline(config, SeqClient([SCAM, text]))
    r = await pipe.analyze(wav_bytes(speechlike(4.0)), source=SourceType.DEMO_LIVE, scenario_id="t1")
    assert r.acoustic.status is Status.UNAVAILABLE              # stage failed, pipeline continued
    assert r.assessment.caution_level is CautionLevel.HIGH_RISK and r.transcript.origin is ResultOrigin.LIVE
    assert "acoustic" in r.assessment.unavailable_detectors
    assert r.guidance and r.guidance.response.origin is ResultOrigin.LIVE
    assert {e.stage for e in pipe.audit.events} >= {"ingest", "inference", "decision"}


async def test_offline_replay_uses_cache_and_no_network(config):
    text, _ = compose_guidance(assessment(CautionLevel.HIGH_RISK, cats=("FINANCIAL_REQUEST", "SECRECY", "URGENCY")), "short")
    live, _ = pipeline(config, SeqClient([SCAM, text]))
    wav = wav_bytes(speechlike(4.0))
    first = await live.analyze(wav, source=SourceType.DEMO_LIVE, scenario_id="t2", save_to_cache=True)
    off, svc = pipeline(config, FakeClient(), mode=Mode.OFFLINE)
    r = await off.analyze(wav, source=SourceType.DEMO_CACHED, scenario_id="t2")
    assert svc.request_count == 0
    assert r.transcript.origin is ResultOrigin.CACHED and r.transcript.transcript == first.transcript.transcript
    assert r.guidance.response.origin is ResultOrigin.CACHED and r.guidance.wav_bytes == first.guidance.wav_bytes
    assert r.assessment.caution_level is first.assessment.caution_level


async def test_offline_cache_miss_is_reported_not_invented(config):
    off, svc = pipeline(config, FakeClient(), mode=Mode.OFFLINE)
    r = await off.analyze(wav_bytes(speechlike(4.0)), source=SourceType.DEMO_CACHED, scenario_id="missing")
    assert r.transcript.status is Status.UNAVAILABLE and svc.request_count == 0
    assert r.assessment.caution_level is CautionLevel.ANALYSIS_UNAVAILABLE
    assert r.guidance.written_fallback and r.notices
    html = render_dashboard(r, None, "OFFLINE", "not called", "AVAILABLE")
    assert "NOT AVAILABLE" in html and "TEXT ONLY" in html          # no CACHED/LIVE chip on missing results
    assert ">CACHED<" not in html and ">LIVE<" not in html
    assert "color:#e6ebf2 !important" in html                       # table text readable in quirks mode / Jupyter


async def test_custom_requires_consent_and_is_never_cached(config):
    pipe, svc = pipeline(config, SeqClient([SCAM, "x"]))
    wav = wav_bytes(speechlike(4.0))
    r = await pipe.analyze(wav, source=SourceType.CUSTOM, speak=False)
    assert r.transcript.status is not Status.AVAILABLE and svc.request_count == 0   # no consent -> no upload
    with pytest.raises(GatewayError):
        await pipe.analyze(wav, source=SourceType.CUSTOM, consent=grant_consent(SourceType.CUSTOM, stt=True, tts=True),
                           save_to_cache=True)
    r = await pipe.analyze(wav, source=SourceType.CUSTOM, consent=grant_consent(SourceType.CUSTOM, stt=True, tts=False), speak=False)
    assert r.transcript.status is Status.AVAILABLE
    assert not (config.project_root / "cache").exists() or not any((config.project_root / "cache").iterdir())


async def test_poor_audio_lowers_confidence(config):
    pipe, _ = pipeline(config, SeqClient(["Hello it is me just calling to say hi and see how you are doing today"]))
    noisy = speechlike(4.0, noise=0.3)
    r = await pipe.analyze(wav_bytes(noisy), source=SourceType.DEMO_LIVE, scenario_id="t3", speak=False)
    assert r.metadata.quality_status in (QualityStatus.POOR, QualityStatus.FAIR)
    if r.metadata.quality_status is QualityStatus.POOR:
        assert r.assessment.caution_level is CautionLevel.INSUFFICIENT_EVIDENCE


async def test_dashboard_escapes_untrusted_transcript(config):
    evil = "<script>alert(1)</script> please send money with gift cards now and keep this secret from family"
    pipe, _ = pipeline(config, SeqClient([evil]))
    r = await pipe.analyze(wav_bytes(speechlike(4.0)), source=SourceType.DEMO_LIVE, scenario_id="t4", speak=False)
    html = render_dashboard(r, None, "LIVE", "AVAILABLE", "UNAVAILABLE")
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert "LIVE" in html and "data:image/png;base64," in html


async def test_session_reset_clears_audit(config):
    pipe, _ = pipeline(config, SeqClient([SCAM]))
    await pipe.analyze(wav_bytes(speechlike(4.0)), source=SourceType.DEMO_LIVE, scenario_id="t5", speak=False)
    assert pipe.audit.events
    pipe.reset_session()
    assert pipe.audit.events == []
