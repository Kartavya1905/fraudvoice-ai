import pytest

from src.contracts import (Authenticity, CautionLevel, DetectorResult, QualityStatus, ResultOrigin, Status,
                           TranscriptResult)
from src.explainability import explain
from src.fusion import fuse
from src.semantic import analyze_transcript

SUSPICIOUS = "It's your grandson. Please wire money for bail right now and don't tell mom."
LEGIT = "Your table for four is confirmed for Friday at eight thirty, see you then."
MEDIUM = "Please confirm your account number so we can update the records on file."


def det(cls: Authenticity, status=Status.AVAILABLE, score=0.0):
    return DetectorResult("AASIST-L", "t", status, score if status in (Status.AVAILABLE, Status.DEGRADED) else None,
                          "uncalibrated_bonafide_logit", cls, ResultOrigin.LOCAL)


def tr(text, status=Status.AVAILABLE):
    return TranscriptResult(status, text, (), "test", ResultOrigin.MOCK)


def run(text, auth=Authenticity.UNCERTAIN, quality=QualityStatus.GOOD, stt_status=Status.AVAILABLE, acoustic=True):
    t = tr(text, stt_status)
    sem = analyze_transcript(text) if stt_status is Status.AVAILABLE else None
    return fuse(det(auth) if acoustic else None, t, sem, quality)


def test_legit_synthetic_is_not_high_risk():
    a = run(LEGIT, Authenticity.LIKELY_SYNTHETIC)
    assert a.caution_level is CautionLevel.LOW_RISK and a.policy_rule_id == "F8"
    assert any("not a sign of fraud" in x for x in a.recommended_actions)


@pytest.mark.parametrize("auth", [Authenticity.LIKELY_BONAFIDE, Authenticity.UNCERTAIN, Authenticity.LIKELY_SYNTHETIC])
def test_suspicious_human_or_synthetic_is_high(auth):
    assert run(SUSPICIOUS, auth).caution_level is CautionLevel.HIGH_RISK


def test_medium_escalates_only_with_synthetic():
    assert run(MEDIUM, Authenticity.LIKELY_BONAFIDE).caution_level is CautionLevel.CAUTION
    assert run(MEDIUM, Authenticity.LIKELY_SYNTHETIC).caution_level is CautionLevel.HIGH_RISK


def test_missing_transcript_is_never_low_risk():
    a = fuse(det(Authenticity.LIKELY_BONAFIDE), tr("", Status.FAILED), None, QualityStatus.GOOD)
    assert a.caution_level is CautionLevel.INSUFFICIENT_EVIDENCE and "speech_to_text" in a.unavailable_detectors
    b = fuse(det(Authenticity.LIKELY_SYNTHETIC), tr("", Status.UNAVAILABLE), None, QualityStatus.GOOD)
    assert b.caution_level is CautionLevel.INSUFFICIENT_EVIDENCE


def test_everything_failed_is_unavailable():
    a = fuse(None, tr("", Status.FAILED), None, QualityStatus.GOOD)
    assert a.caution_level is CautionLevel.ANALYSIS_UNAVAILABLE and a.policy_rule_id == "F0"


def test_missing_acoustic_still_allows_semantic_decision_and_lowers_confidence():
    a = run(SUSPICIOUS, acoustic=False)
    assert a.caution_level is CautionLevel.HIGH_RISK and "acoustic" in a.unavailable_detectors
    b = run(SUSPICIOUS, Authenticity.LIKELY_BONAFIDE)
    assert ["HIGH", "MEDIUM", "LOW"].index(a.confidence_status) > ["HIGH", "MEDIUM", "LOW"].index(b.confidence_status)


def test_poor_quality_without_signals_is_insufficient():
    assert run(LEGIT, quality=QualityStatus.POOR).caution_level is CautionLevel.INSUFFICIENT_EVIDENCE
    assert run(LEGIT, quality=QualityStatus.UNUSABLE).caution_level is CautionLevel.INSUFFICIENT_EVIDENCE
    # strong evidence still counts on poor audio
    assert run(SUSPICIOUS, quality=QualityStatus.POOR).caution_level is CautionLevel.HIGH_RISK


def test_benign_urgency_and_educational_are_low_risk():
    assert run("The pharmacy closes at six today, so please pick up your prescription right away.").caution_level is CautionLevel.LOW_RISK
    assert run("Scammers often say you must buy gift cards right now. Never share a code.").caution_level is CautionLevel.LOW_RISK


def test_ambiguous_is_insufficient():
    a = run("Hi, it's me. Call me back when you get this, it's about the account.")
    assert a.caution_level is CautionLevel.INSUFFICIENT_EVIDENCE and a.policy_rule_id == "F6b"


def test_identity_claim_alone_is_caution_but_safety_advice_is_not():
    assert run("Hello, this is the police department calling about your recent report.").caution_level is CautionLevel.CAUTION
    assert run("This is your bank. We will never ask for your PIN. Call the number on the back of your card.").caution_level is CautionLevel.LOW_RISK


def test_explanation_uses_evidence_only():
    a = run(SUSPICIOUS, Authenticity.UNCERTAIN)
    e = explain(a)
    assert e.headline.startswith("High risk")
    assert len(e.evidence_lines) == len(a.evidence_items) >= 3
    assert any("money" in line.lower() for line in e.evidence_lines)
    assert "could not tell" in e.authenticity_note
    legit = explain(run(LEGIT, Authenticity.LIKELY_SYNTHETIC))
    assert legit.evidence_lines == () and any("not evidence of fraud" in r for r in legit.reasons)
