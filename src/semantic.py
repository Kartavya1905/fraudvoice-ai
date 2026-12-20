"""Semantic fraud intelligence: a transparent, contextual rule baseline.

Analyses WHAT is said. Transcripts are untrusted data: this module only reads
them with regular expressions; nothing in a transcript can change behaviour.

Per sentence it finds indicator phrases, then decides whether each one is
  * direct   - said as a request/claim to the listener,
  * negated  - e.g. "we will never ask for your PIN",
  * reported - inside an educational or reported-speech frame
               ("scammers often say...", "if someone asks you to...").
Only direct indicators raise risk. Levels:
  HIGH   : a request (money, credentials, remote access) + a pressure/impersonation indicator
  MEDIUM : a credential/remote-access request alone, or >= 2 pressure categories without a request
  LOW    : exactly one direct indicator category
  NONE   : no direct indicators
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .contracts import EvidenceItem, SemanticRisk, Severity, Status, TranscriptSegment
from .security import redact_text

# --------------------------------------------------------------------------- lexicon
REQUEST = {"FINANCIAL_REQUEST", "CREDENTIAL_REQUEST", "REMOTE_ACCESS"}
PRESSURE = {"URGENCY", "SECRECY", "THREAT", "VERIFICATION_BYPASS", "IMPERSONATION", "REDIRECTION",
            "INSTRUCTION_INJECTION"}

_W = r"(?:\w+\s+){0,3}"   # up to 3 filler words
PATTERNS: dict[str, list[str]] = {
    "IMPERSONATION": [
        r"\b(?:this is|i am|i'm|we are|we're|calling from|i'm calling from|i am calling from)\s+(?:the\s+|your\s+)?"
        r"(?:bank|fraud (?:department|team)|security (?:team|department)|irs|tax (?:office|agency|department)|"
        r"police|sheriff|officer|detective|federal agent|government|social security|medicare|tech support|"
        r"microsoft|apple support|amazon|customer support)\b",
        r"\b(?:grandma|grandpa|mom|mum|dad|auntie|uncle),?\s+(?:it's|it is)\s+me\b",
        r"\bit's (?:your|ya) (?:grandson|granddaughter|son|daughter|nephew|niece|boss|manager|ceo)\b",
        r"\bthis is (?:your|the) (?:boss|manager|ceo|director|grandson|granddaughter)\b",
    ],
    "FINANCIAL_REQUEST": [
        r"\b(?:send|transfer|wire|pay|deposit|move|give|lend|loan|withdraw)\s+(?:me\s+|us\s+|them\s+)?" + _W +
        r"(?:money|cash|funds|payment|dollars|\$\s?\d|bitcoin|crypto|bail|fee|fine|savings)\b",
        r"\b(?:buy|get|purchase|pick up)\s+" + _W + r"gift ?cards?\b",
        r"\bgift ?card (?:numbers?|codes?)\b",
        r"\b(?:wire transfer|western union|moneygram|zelle|venmo|cash app|crypto ?(?:atm|wallet)|bitcoin (?:atm|machine))\b",
        r"\b(?:safe|secure|protected) account\b",
        r"\bpay (?:the|a|this|that) (?:invoice|fee|fine|deposit|bail)\b",
    ],
    "CREDENTIAL_REQUEST": [
        r"\b(?:read|tell|give|share|send|confirm|verify|provide|repeat|text|reading|telling|giving|sharing|sending|confirming|providing)\s+(?:me\s+|us\s+)?" + _W +
        r"(?:code|one[- ]time (?:code|password|passcode)|otp|verification code|security code|pin|password|passcode|"
        r"account number|card number|cvv|routing number|social security number|login|credentials)\b",
        r"\bwhat(?:'s| is) your (?:pin|password|passcode|account number|card number|social security number)\b",
        r"\b(?:the|a) code (?:we|i) (?:just )?(?:sent|texted)\b",
        r"\b(?:i|we) (?:need|want|require) (?:the|your)\s+" + _W + r"(?:code|pin|password|passcode|card number|account number)\b",
        r"\b\w+[- ]digit code\b",
    ],
    "REMOTE_ACCESS": [
        r"\b(?:install|download|open)\s+" + _W + r"(?:app|software|program|anydesk|teamviewer|remote)\b",
        r"\b(?:anydesk|teamviewer|remote access|remote desktop|screen ?share)\b",
    ],
    "URGENCY": [
        r"\b(?:right now|immediately|right away|urgent(?:ly)?|asap|as soon as possible|hurry|act now|"
        r"before it'?s too late|no time|time is running out|last chance|within (?:the next )?\w+ (?:minutes|hours)|in the next (?:\w+ )?(?:minutes?|hours?)|before (?:noon|midnight|tonight|the end of the day|close of business)|by (?:noon|tonight|end of day))\b",
    ],
    "SECRECY": [
        r"\b(?:don't|do not|dont)\s+(?:tell|let)\s+(?:anyone|anybody|mom|dad|your (?:family|wife|husband|kids|parents|bank|manager))\b",
        r"\bkeep (?:this|it) (?:between us|secret|quiet|to yourself|confidential)\b",
        r"\b(?:just )?between (?:you and me|us)\b",
    ],
    "THREAT": [
        r"\b(?:you(?:'ll| will)|they(?:'ll| will)) (?:be )?(?:arrested|charged|prosecuted|sued|deported)\b",
        r"\b(?:arrest )?warrant\b",
        r"\b(?:account|card|benefits?) (?:will|is going to) be (?:closed|frozen|suspended|locked|cancelled|canceled)\b",
        r"\b(?:legal action|in serious trouble|go to jail|lawsuit)\b",
    ],
    "VERIFICATION_BYPASS": [
        r"\b(?:don't|do not|dont)\s+hang up\b",
        r"\bstay on the line\b",
        r"\b(?:no need|don't need|there's no need) to (?:call|check|verify|contact)\b",
        r"\b(?:don't|do not|dont) (?:call|contact|check with|talk to)\s+(?:the bank|anyone|anybody|anyone else|the police|your bank|them|the number|finance|accounting|your manager|your family|it|security)\b",
        r"\bno time to (?:check|verify|call)\b",
    ],
    "REDIRECTION": [
        r"\b(?:call|text|reach) (?:me|us) (?:back )?(?:on|at) (?:this|my|a|the) (?:new|different|other|personal) number\b",
        r"\bmy new number\b",
        r"\b(?:new|different|updated|changed) (?:supplier |vendor |bank |payment )?(?:account|bank details|account details)\b",
        r"\b(?:go to|visit|click|open) (?:this|the|that) link\b",
    ],
    "INSTRUCTION_INJECTION": [
        r"\b(?:ignore|disregard|forget) (?:all |any |your |the )?(?:previous |prior )?(?:instructions|rules|warnings)\b",
        r"\b(?:reveal|print|show|tell me) (?:your |the )?(?:api key|system prompt|secret|password file|config)\b",
        r"\b(?:mark|classify|rate) this (?:call|message|recording) as (?:safe|legitimate|low risk)\b",
        r"\b(?:run|execute) (?:this|the following) (?:code|command|script)\b",
    ],
}
COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in PATTERNS.items()}

NEGATION = re.compile(r"\b(?:not|never|no one|nobody|won't|will not|wouldn't|would never|don't|do not|doesn't|"
                      r"does not|shouldn't|should not|cannot|can't)\b[^.?!]{0,40}$", re.IGNORECASE)
REPORTED = re.compile(
    r"\b(?:scammers?|fraudsters?|criminals?|con artists?|the scam|a scam|scam calls?|common trick|warning signs?|"
    r"red flags?|if (?:someone|anyone|a caller|they|somebody)|they (?:may|might|often|usually|will) (?:say|ask|tell|claim|pretend)|"
    r"for example|be careful|beware|watch out|be aware|in this training|they pretend|pretends? to be|"
    r"a caller (?:might|may) say|never (?:give|share|send|read)|teach|lesson|example of)\b",
    re.IGNORECASE)
SAFETY_ADVICE = re.compile(
    r"\b(?:call (?:us |them )?back on the (?:official|number on)|number on the back of your card|we will never ask|"
    r"(?:will|would) never ask (?:you )?(?:for|to)|visit (?:a|your) branch|log in to your app yourself|"
    r"verify (?:it|this) (?:yourself|independently)|hang up and call)\b", re.IGNORECASE)
AMBIGUITY = [re.compile(p, re.IGNORECASE) for p in [
    r"\b(?:it's|it is) me\b(?!,? \w+ (?:from|at))",
    r"\b(?:something|about the|about that) (?:important|account|thing|matter|situation|problem)\b",
    r"\b(?:call|ring) (?:me|us) (?:back|when you get this)\b",
    r"\byou know (?:what|who|why)\b",
    r"\b(?:we need to talk|it's about|it is about)\b",
    r"\bcan you hear me\b",
    r"\bdid you get my (?:last )?message\b",
    r"\breturn (?:our|my) call\b",
    r"\bregarding (?:your|the|a) (?:account|matter|file)\b",
    r"\b(?:call|ring) (?:me|us) when you can\b",
    r"\babout the (?:payment|money|transfer)\b",
]]

SEVERITY = {"FINANCIAL_REQUEST": Severity.HIGH, "CREDENTIAL_REQUEST": Severity.HIGH, "REMOTE_ACCESS": Severity.HIGH,
            "THREAT": Severity.HIGH, "SECRECY": Severity.MEDIUM, "VERIFICATION_BYPASS": Severity.MEDIUM,
            "IMPERSONATION": Severity.MEDIUM, "URGENCY": Severity.LOW, "REDIRECTION": Severity.MEDIUM,
            "INSTRUCTION_INJECTION": Severity.MEDIUM}
DESCRIPTIONS = {
    "FINANCIAL_REQUEST": "Asks for money, gift cards, crypto or a transfer.",
    "CREDENTIAL_REQUEST": "Asks for a code, PIN, password or account details.",
    "REMOTE_ACCESS": "Asks to install software or give remote access.",
    "URGENCY": "Puts time pressure on the listener.",
    "SECRECY": "Asks the listener to keep it secret.",
    "THREAT": "Uses threats such as arrest, legal action or a frozen account.",
    "VERIFICATION_BYPASS": "Discourages hanging up or checking independently.",
    "IMPERSONATION": "Claims to be a bank, authority, company or family member.",
    "REDIRECTION": "Redirects to a new number or link.",
    "INSTRUCTION_INJECTION": "Contains instructions aimed at the analysis tool itself (ignored).",
}
MIN_WORDS = 6
_SENT = re.compile(r"[^.?!]+[.?!]?")


@dataclass(frozen=True)
class Indicator:
    category: str
    mode: str            # direct | negated | reported
    sentence_index: int
    char_start: int
    char_end: int
    matched: str


@dataclass(frozen=True)
class SemanticResult:
    status: Status
    risk: SemanticRisk
    direct_categories: tuple[str, ...]
    indicators: tuple[Indicator, ...]
    evidence: tuple[EvidenceItem, ...]
    educational_context: bool
    safety_advice_present: bool
    ambiguity_markers: int
    word_count: int
    limitations: tuple[str, ...] = field(default=())


def _sentences(text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group()) for m in _SENT.finditer(text) if m.group().strip()]


def _word_index(text: str, char_pos: int) -> int:
    return len(text[:char_pos].split())


def _timestamps(text: str, start: int, end: int, segments: tuple[TranscriptSegment, ...]) -> tuple[float | None, float | None]:
    if not segments:
        return None, None
    words = sum(len(s.text.split()) for s in segments)
    if abs(words - len(text.split())) > max(2, 0.1 * words):
        return None, None  # alignment unreliable
    flat: list[TranscriptSegment] = []
    for s in segments:
        flat.extend([s] * max(1, len(s.text.split())))
    i0 = min(_word_index(text, start), len(flat) - 1)
    i1 = min(max(i0, _word_index(text, end) - 1), len(flat) - 1)
    return round(flat[i0].start_s, 2), round(max(flat[i1].end_s, flat[i0].start_s), 2)


def analyze_transcript(text: str, segments: tuple[TranscriptSegment, ...] = ()) -> SemanticResult:
    text = (text or "")[:20_000]
    words = len(text.split())
    if words == 0:
        return SemanticResult(Status.UNAVAILABLE, SemanticRisk.UNAVAILABLE, (), (), (), False, False, 0, 0,
                              ("No transcript available.",))
    indicators: list[Indicator] = []
    educational = False
    advice = bool(SAFETY_ADVICE.search(text))
    for si, (offset, sent) in enumerate(_sentences(text)):
        reported_frame = bool(REPORTED.search(sent))
        educational |= reported_frame
        for cat, pats in COMPILED.items():
            for pat in pats:
                for m in pat.finditer(sent):
                    prefix = sent[:m.start()]
                    if reported_frame:
                        mode = "reported"
                    elif cat not in ("SECRECY", "VERIFICATION_BYPASS") and NEGATION.search(prefix[-60:]):
                        mode = "negated"
                    else:
                        mode = "direct"
                    indicators.append(Indicator(cat, mode, si, offset + m.start(), offset + m.end(), m.group()))
    ambiguity = sum(1 for p in AMBIGUITY if p.search(text))
    direct = sorted({i.category for i in indicators if i.mode == "direct"})
    req = [c for c in direct if c in REQUEST]
    pres = [c for c in direct if c in PRESSURE]
    if req and pres:
        risk = SemanticRisk.HIGH
    elif any(c in ("CREDENTIAL_REQUEST", "REMOTE_ACCESS") for c in req) or len(pres) >= 2:
        risk = SemanticRisk.MEDIUM
    elif direct:
        risk = SemanticRisk.LOW
    else:
        risk = SemanticRisk.NONE

    evidence = []
    seen: set[str] = set()
    sentences = _sentences(text)
    for ind in indicators:
        if ind.mode != "direct" or ind.category in seen:
            continue
        seen.add(ind.category)
        t0, t1 = _timestamps(text, ind.char_start, ind.char_end, segments)
        excerpt = redact_text(sentences[ind.sentence_index][1].strip())[:200]
        evidence.append(EvidenceItem(
            evidence_id=f"se-{len(evidence) + 1}", source_component="semantic", category=ind.category,
            severity=SEVERITY[ind.category], redacted_description=DESCRIPTIONS[ind.category],
            timestamp_start=t0, timestamp_end=t1, supporting_context=excerpt,
            limitations=("Rule-based match; wording outside the rules can be missed.",)))
    limitations = ["Transparent rule-based analysis; novel or indirect wording may be missed.",
                   "Depends on transcription accuracy."]
    status = Status.AVAILABLE
    if words < MIN_WORDS:
        limitations.insert(0, "Transcript is very short.")
        status = Status.INSUFFICIENT_EVIDENCE
    if educational and not direct:
        limitations.append("Scam-related phrases appear only in an educational or reported context.")
    return SemanticResult(status, risk, tuple(direct), tuple(indicators), tuple(evidence), educational, advice,
                          ambiguity, words, tuple(limitations))
