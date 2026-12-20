"""Gradium voice defence: calm, templated spoken guidance and safe follow-up answers.

Guidance is assembled only from the structured RiskAssessment (enums, rule
IDs, evidence categories). No transcript text is ever spoken, so instructions
hidden in a recording cannot reach the voice output.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .contracts import (Authenticity, CautionLevel, ConsentRecord, ErrorCode, QualityStatus, ResultOrigin,
                        RiskAssessment, SourceType, Status, VoiceResponse)
from .explainability import RULE_TEXT
from .security import contains_sensitive, redact_text
from .voice_reliability import PhraseCheck, check_critical_phrases, normalize_for_speech

GUIDANCE_VOICE = ("3ZFJotntJMBwFIHQ", "Owen")   # catalog: "clear, crisp, polite, composed"
MAX_CHARS = 600

REASON = {
    "FINANCIAL_REQUEST": "it asks for money", "CREDENTIAL_REQUEST": "it asks for a code or password",
    "REMOTE_ACCESS": "it asks you to install software", "URGENCY": "it rushes you",
    "SECRECY": "it asks you to keep it secret", "THREAT": "it uses threats",
    "VERIFICATION_BYPASS": "it tells you not to hang up or check", "REDIRECTION": "it sends you to a new number or link",
    "IMPERSONATION": "the caller claims to be someone you would trust",
    "INSTRUCTION_INJECTION": "it contains strange instructions",
}
ORDER = ["FINANCIAL_REQUEST", "CREDENTIAL_REQUEST", "REMOTE_ACCESS", "THREAT", "IMPERSONATION", "SECRECY",
         "VERIFICATION_BYPASS", "URGENCY", "REDIRECTION", "INSTRUCTION_INJECTION"]
AUTH = {
    Authenticity.UNCERTAIN: "The voice itself could not be confirmed as human or computer generated.",
    Authenticity.LIKELY_SYNTHETIC: "The voice may also be computer generated.",
    Authenticity.LIKELY_BONAFIDE: "The voice sounds human, but a real voice can still be part of a scam.",
    Authenticity.UNAVAILABLE: "",
}
CRITICAL = {
    CautionLevel.HIGH_RISK: ["do not send money", "hang up", "a number you already trust"],
    CautionLevel.CAUTION: ["a number you already trust"],
    CautionLevel.LOW_RISK: ["no strong warning signs"],
    CautionLevel.INSUFFICIENT_EVIDENCE: ["not enough clear information", "a number you already trust"],
    CautionLevel.ANALYSIS_UNAVAILABLE: ["could not be completed", "a number you already trust"],
}
REWRITES = {"hang up": "end the call", "a number you already trust": "a phone number you know is real",
            "do not send money": "never send money", "no strong warning signs": "no clear warning signs",
            "not enough clear information": "too little information", "could not be completed": "did not finish"}
FOLLOW_UPS = {
    "why_flagged": "Why was this message flagged?",
    "synthetic_means_fraud": "Does synthetic speech mean fraud?",
    "what_next": "What should I do next?",
    "verify_speaker": "Can you verify who the speaker is?",
    "why_uncertain": "Why is the analysis uncertain?",
}
LEVEL_WORDS = {CautionLevel.HIGH_RISK: "high risk", CautionLevel.CAUTION: "worth caution",
               CautionLevel.LOW_RISK: "low risk", CautionLevel.INSUFFICIENT_EVIDENCE: "unclear",
               CautionLevel.ANALYSIS_UNAVAILABLE: "not assessed"}


def _reasons(a: RiskAssessment, n: int = 3) -> list[str]:
    cats = {e.category for e in a.evidence_items if e.source_component == "semantic"}
    return [REASON[c] for c in ORDER if c in cats][:n]


def _join(items: list[str]) -> str:
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + ", and " + items[-1]


def compose_guidance(a: RiskAssessment, mode: str = "short") -> tuple[str, list[str]]:
    """Return (guidance text, critical phrases) for mode short | detailed | simple."""
    lvl, reasons, auth = a.caution_level, _join(_reasons(a)), AUTH[a.authenticity_status]
    synth_note = (" The voice may be computer generated, and that alone is not a sign of fraud."
                  if a.authenticity_status is Authenticity.LIKELY_SYNTHETIC else "")
    if lvl is CautionLevel.HIGH_RISK:
        text = {"short": f"Warning. This message shows signs of a scam: {reasons}. Do not send money, gift cards, or any code. "
                         "Hang up, and call back on a number you already trust.",
                "detailed": f"FraudVoice found several warning signs: {reasons}. {auth} Please do not send money, gift cards, "
                            "or any code, and do not share personal details. Hang up, and call the person or organisation back "
                            "on a number you already trust, such as one saved in your contacts or printed on your card. "
                            "If you are unsure, talk to someone you trust before doing anything.",
                "simple": "This could be a scam. Do not send money or codes. Hang up, and call back on a number you already trust."}[mode]
    elif lvl is CautionLevel.CAUTION:
        why = f" because {reasons}" if reasons else ""
        text = {"short": f"Caution. Something in this message is worth checking{why}. Before you act, check it using a number you already trust.",
                "detailed": f"FraudVoice found a warning sign{why}. {auth} This does not prove a scam, but please pause. "
                            "Before you act, check the request using a number you already trust, not one given in the message.",
                "simple": "Be careful. Check this first by calling a number you already trust."}[mode]
    elif lvl is CautionLevel.LOW_RISK:
        text = {"short": "No strong warning signs were found in this message." + synth_note,
                "detailed": "No strong warning signs were found in this message. It does not ask for money, codes, or access, "
                            "and it does not pressure you." + synth_note +
                            " As always, if anyone asks for money or codes, check with them using a number you already trust.",
                "simple": "This looks okay. No strong warning signs were found." + synth_note}[mode]
    elif lvl is CautionLevel.INSUFFICIENT_EVIDENCE:
        text = {"short": "There is not enough clear information to judge this message. If it asks you to do anything, check first using a number you already trust.",
                "detailed": "There is not enough clear information to judge this message. It may be too short, unclear, or vague "
                            "about who is calling and why. If it asks you to do anything, check first using a number you already trust.",
                "simple": "There is not enough clear information to judge this. Check first using a number you already trust."}[mode]
    else:
        text = ("The analysis could not be completed. Treat any unexpected request for money or codes with care, "
                "and check first using a number you already trust.")
    return text, list(CRITICAL[lvl])


def answer_follow_up(question_id: str, a: RiskAssessment, quality: QualityStatus = QualityStatus.GOOD) -> str:
    """Fixed, safe answers to the five supported questions. Unknown IDs get a safe refusal."""
    if question_id == "why_flagged":
        reasons = _join(_reasons(a))
        base = f"This message was rated {LEVEL_WORDS[a.caution_level]}. {RULE_TEXT.get(a.policy_rule_id, '')}"
        return base + (f" In particular, {reasons}." if reasons else "")
    if question_id == "synthetic_means_fraud":
        return ("No. Many honest services use computer voices. A synthetic voice is only one clue. "
                "What matters most is what the caller asks you to do, such as sending money or sharing a code.")
    if question_id == "what_next":
        return " ".join(a.recommended_actions)
    if question_id == "verify_speaker":
        return ("No. FraudVoice cannot confirm who is speaking, and voices can be copied. "
                "To be sure, hang up and call the person back on a number you already trust.")
    if question_id == "why_uncertain":
        why = []
        if a.authenticity_status in (Authenticity.UNCERTAIN, Authenticity.UNAVAILABLE):
            why.append("the voice detector cannot reliably tell modern computer voices from human ones")
        if quality in (QualityStatus.POOR, QualityStatus.UNUSABLE):
            why.append("the recording quality is poor")
        if a.unavailable_detectors:
            why.append("some checks were unavailable")
        if a.policy_rule_id == "F6b":
            why.append("the message does not say clearly who is calling or why")
        return ("The analysis is uncertain because " + _join(why) + ".") if why else \
            "The main checks finished, but no automated tool is ever certain. When in doubt, verify independently."
    return "I can only answer the listed safety questions about this analysis."


@dataclass
class GuidanceOutput:
    response: VoiceResponse
    wav_bytes: bytes | None
    checks: list[PhraseCheck] = field(default_factory=list)
    attempts: int = 0
    written_fallback: bool = False


def prepare_text(text: str) -> tuple[str, str]:
    """Return (sanitized, normalized) text, both bounded and free of sensitive data."""
    sanitized = redact_text(text)[:MAX_CHARS]
    return sanitized, normalize_for_speech(sanitized)[:MAX_CHARS]


async def speak_guidance(service, text: str, critical: list[str], *, source: SourceType,
                         consent: ConsentRecord | None = None, verify: bool = True,
                         voice_id: str = GUIDANCE_VOICE[0]) -> GuidanceOutput:
    """Generate guidance speech; optionally verify critical phrases by round-trip STT.

    At most one regeneration (after rewriting the missed phrases). If it still
    fails, the audio is withheld and the written guidance is used instead.
    """
    from .audio import decode_wav, float_to_pcm16, resample, to_mono
    sanitized, normalized = prepare_text(text)
    if contains_sensitive(normalized):
        resp = VoiceResponse(sanitized, normalized, Status.FAILED, ResultOrigin.LIVE, error_code=ErrorCode.UNSAFE_TEXT)
        return GuidanceOutput(resp, None, written_fallback=True)
    current, phrases = normalized, list(critical)
    total_credits = 0.0
    for attempt in (1, 2):
        out = await service.tts(current, voice_id, source=source, consent=consent)
        total_credits += out.response.estimated_credits
        if out.response.generation_status is not Status.AVAILABLE or not verify:
            resp = replace(out.response, sanitized_text=sanitized, normalized_text=current,
                           estimated_credits=total_credits,
                           verification_status="NOT_RUN" if out.wav_bytes else "NO_AUDIO")
            return GuidanceOutput(resp, out.wav_bytes, attempts=attempt, written_fallback=out.wav_bytes is None)
        x, h = decode_wav(out.wav_bytes, service.config.limits)
        pcm = float_to_pcm16(resample(to_mono(x), h.sample_rate, 24_000))
        tr = await service.stt(pcm, source=source, consent=consent)
        total_credits += tr.estimated_credits
        if tr.status is not Status.AVAILABLE:
            resp = replace(out.response, sanitized_text=sanitized, normalized_text=current,
                           estimated_credits=total_credits, verification_status="STT_UNAVAILABLE")
            return GuidanceOutput(resp, out.wav_bytes, attempts=attempt)
        checks = check_critical_phrases(phrases, tr.transcript)
        missed = [c.phrase for c in checks if not c.found]
        if not missed:
            status = "VERIFIED" if attempt == 1 else "VERIFIED_AFTER_REWRITE"
            resp = replace(out.response, sanitized_text=sanitized, normalized_text=current,
                           estimated_credits=total_credits, verification_status=status)
            return GuidanceOutput(resp, out.wav_bytes, checks, attempt)
        if attempt == 2:
            break
        for p in missed:  # rewrite once, then regenerate
            alt = REWRITES.get(p)
            if alt:
                current = current.replace(p, alt)
                phrases = [alt if q == p else q for q in phrases]
    resp = replace(out.response, sanitized_text=sanitized, normalized_text=current, estimated_credits=total_credits,
                   generation_status=Status.DEGRADED, verification_status="FAILED_TEXT_FALLBACK")
    return GuidanceOutput(resp, None, checks, 2, written_fallback=True)
