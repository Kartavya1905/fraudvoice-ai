"""Deterministic multimodal risk fusion (ARCHITECTURE.md section 7).

Authenticity (how it sounds) and intent (what is said) are kept separate:
synthetic speech alone never raises the caution level, and a missing detector
is never read as "no risk". First matching rule wins; its ID is stored.
"""
from __future__ import annotations

import uuid

from .contracts import (Authenticity, CautionLevel, DetectorResult, QualityStatus, RiskAssessment, SemanticRisk,
                        Status, TranscriptResult)
from .semantic import SemanticResult

AMBIGUITY_MIN = 2
ACTIONS = {
    CautionLevel.HIGH_RISK: (
        "Do not send money, gift cards, crypto, or any code.",
        "Hang up and call back using a number you already trust, such as your contacts or the number on your card.",
        "Talk to someone you trust before doing anything.",
        "If you already shared details, call your bank on its official number."),
    CautionLevel.CAUTION: (
        "Pause before acting on this request.",
        "Check it through a separate, trusted channel, such as calling back on a number you already know."),
    CautionLevel.LOW_RISK: (
        "No strong warning signs were found. Normal care still applies.",),
    CautionLevel.INSUFFICIENT_EVIDENCE: (
        "There is not enough clear information to judge this message.",
        "If it asks you to do something, verify independently first."),
    CautionLevel.ANALYSIS_UNAVAILABLE: (
        "The analysis could not be completed.",
        "Treat unexpected requests for money or codes with caution and verify independently."),
}


def _confidence(steps_down: int) -> str:
    return ("HIGH", "MEDIUM", "LOW", "LOW")[min(steps_down, 3)]


def fuse(acoustic: DetectorResult | None, transcript: TranscriptResult | None, semantic: SemanticResult | None,
         quality: QualityStatus) -> RiskAssessment:
    available, unavailable, limitations = [], [], []
    auth = Authenticity.UNAVAILABLE
    if acoustic is not None and acoustic.status in (Status.AVAILABLE, Status.DEGRADED):
        available.append(acoustic.detector_name)
        auth = acoustic.classification
        if acoustic.status is Status.DEGRADED:
            limitations.append("Acoustic authenticity result is degraded or uncertain.")
    else:
        unavailable.append("acoustic")
    stt_ok = transcript is not None and transcript.status in (Status.AVAILABLE, Status.INSUFFICIENT_EVIDENCE)
    (available if stt_ok else unavailable).append("speech_to_text")
    sem_ok = semantic is not None and semantic.status is not Status.UNAVAILABLE and stt_ok
    (available if sem_ok else unavailable).append("semantic")
    srisk = semantic.risk if sem_ok else SemanticRisk.UNAVAILABLE

    steps = len(unavailable) + (1 if quality is QualityStatus.POOR else 0) + (1 if auth is Authenticity.UNCERTAIN else 0)
    evidence = tuple((acoustic.evidence if acoustic else ()) + (semantic.evidence if sem_ok else ()))
    direct = set(semantic.direct_categories) if sem_ok else set()

    def make(rule: str, level: CautionLevel, extra: tuple[str, ...] = ()) -> RiskAssessment:
        actions = ACTIONS[level]
        if level is CautionLevel.LOW_RISK and auth is Authenticity.LIKELY_SYNTHETIC:
            actions = actions + ("The voice may be synthetic. That alone is not a sign of fraud.",)
        return RiskAssessment(analysis_id=uuid.uuid4().hex[:12], authenticity_status=auth, semantic_risk=srisk,
                              caution_level=level, confidence_status=_confidence(steps), policy_rule_id=rule,
                              evidence_items=evidence, available_detectors=tuple(available),
                              unavailable_detectors=tuple(unavailable),
                              limitations=tuple(limitations) + extra + (semantic.limitations if sem_ok else ()),
                              recommended_actions=actions)

    if not stt_ok and (acoustic is None or acoustic.status not in (Status.AVAILABLE, Status.DEGRADED)):
        return make("F0", CautionLevel.ANALYSIS_UNAVAILABLE)
    if not sem_ok:
        return make("F5", CautionLevel.INSUFFICIENT_EVIDENCE,
                    ("Without a transcript, voice analysis alone cannot establish fraud.",))
    if quality is QualityStatus.UNUSABLE or semantic.word_count < 3:
        return make("F1", CautionLevel.INSUFFICIENT_EVIDENCE, ("Too little usable speech.",))
    if srisk is SemanticRisk.HIGH:
        return make("F2", CautionLevel.HIGH_RISK)
    if srisk is SemanticRisk.MEDIUM and auth is Authenticity.LIKELY_SYNTHETIC:
        return make("F3", CautionLevel.HIGH_RISK)
    if srisk is SemanticRisk.MEDIUM:
        return make("F4", CautionLevel.CAUTION)
    if quality is QualityStatus.POOR:
        return make("F6", CautionLevel.INSUFFICIENT_EVIDENCE, ("Poor audio quality limits the analysis.",))
    vague = semantic.ambiguity_markers >= AMBIGUITY_MIN or (semantic.ambiguity_markers >= 1 and semantic.word_count < 10)
    if not direct and (vague or semantic.status is Status.INSUFFICIENT_EVIDENCE):
        return make("F6b", CautionLevel.INSUFFICIENT_EVIDENCE, ("The message is vague about who is calling or why.",))
    if srisk is SemanticRisk.LOW and "IMPERSONATION" in direct and not semantic.safety_advice_present:
        return make("F7", CautionLevel.CAUTION, ("The caller claims an identity that cannot be confirmed from audio.",))
    return make("F8", CautionLevel.LOW_RISK)
