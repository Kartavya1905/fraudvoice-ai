"""Evidence-based explanations. Every sentence is built from the structured
assessment (enums, rule IDs, evidence items), never from free transcript text
except redacted excerpts that the semantic engine already produced."""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import Authenticity, CautionLevel, RiskAssessment, SemanticRisk

LEVEL_TEXT = {
    CautionLevel.HIGH_RISK: "High risk: this message shows several signs of a scam.",
    CautionLevel.CAUTION: "Caution: this message shows a warning sign worth checking.",
    CautionLevel.LOW_RISK: "Low risk: no strong warning signs were found.",
    CautionLevel.INSUFFICIENT_EVIDENCE: "Not enough evidence to judge this message.",
    CautionLevel.ANALYSIS_UNAVAILABLE: "The analysis could not be completed.",
}
AUTH_TEXT = {
    Authenticity.LIKELY_BONAFIDE: "The voice resembles natural human speech to the acoustic model.",
    Authenticity.LIKELY_SYNTHETIC: "The acoustic model found signs of synthetic or converted speech.",
    Authenticity.UNCERTAIN: "The acoustic model could not tell whether the voice is human or synthetic.",
    Authenticity.UNAVAILABLE: "Voice authenticity could not be assessed.",
}
RULE_TEXT = {
    "F0": "No detector produced a result.",
    "F1": "There was too little usable speech.",
    "F2": "The message makes a request (money, codes or access) together with pressure or an identity claim.",
    "F3": "A sensitive request or strong pressure was found, and the voice may be synthetic.",
    "F4": "A sensitive request or strong pressure was found.",
    "F5": "No transcript was available, and the sound of a voice alone cannot show fraud.",
    "F6": "Audio quality was too poor to rule anything out.",
    "F6b": "The message is too vague about who is calling and why.",
    "F7": "The caller claims an identity, which a voice alone cannot confirm.",
    "F8": "No request for money, codes or access, and no pressure tactics were found.",
}


@dataclass(frozen=True)
class Explanation:
    headline: str
    reasons: tuple[str, ...]
    evidence_lines: tuple[str, ...]
    authenticity_note: str
    detectors_line: str
    limitations: tuple[str, ...]
    actions: tuple[str, ...]


def _ts(e) -> str:
    if e.timestamp_start is None:
        return ""
    return f" [{e.timestamp_start:.1f}s–{e.timestamp_end:.1f}s]"


def explain(a: RiskAssessment) -> Explanation:
    reasons = [RULE_TEXT.get(a.policy_rule_id, "")]
    if a.semantic_risk in (SemanticRisk.NONE, SemanticRisk.LOW) and a.authenticity_status is Authenticity.LIKELY_SYNTHETIC:
        reasons.append("A synthetic voice by itself is not evidence of fraud.")
    evidence = tuple(f"{e.redacted_description}{_ts(e)}" + (f' — "{e.supporting_context}"' if e.source_component == "semantic" else "")
                     for e in a.evidence_items)
    detectors = "Used: " + (", ".join(a.available_detectors) or "none")
    if a.unavailable_detectors:
        detectors += " · Unavailable: " + ", ".join(a.unavailable_detectors)
    return Explanation(LEVEL_TEXT[a.caution_level], tuple(r for r in reasons if r), evidence,
                       AUTH_TEXT[a.authenticity_status], detectors,
                       tuple(dict.fromkeys(a.limitations)), a.recommended_actions)
