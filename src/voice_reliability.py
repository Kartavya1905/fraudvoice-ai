"""Voice reliability: make FraudVoice's own spoken output say what it means.

Before TTS: `normalize_for_speech` rewrites numbers, money, percentages, times,
ISO dates, ordinals, units and common abbreviations into words.
After TTS: `check_critical_phrases` compares a round-trip transcript with the
safety phrases that must survive. Round-trip STT is a check, not proof.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text_metrics import normalize_words

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
       "twelve": "twelfth"}


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + int_to_words(rest))
    for value, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= value:
            rest = n % value
            return int_to_words(n // value) + " " + name + ("" if rest == 0 else " " + int_to_words(rest))
    raise ValueError(n)


def ordinal_words(n: int) -> str:
    w = int_to_words(n)
    head, _, last = w.rpartition(" ") if " " in w else ("", "", w)
    hy_head, hy, hy_last = last.rpartition("-")
    base = hy_last if hy else last
    if base in ORD:
        o = ORD[base]
    elif base.endswith("y"):
        o = base[:-1] + "ieth"
    else:
        o = base + "th"
    last = (hy_head + "-" + o) if hy else o
    return (head + " " + last).strip()


def year_words(y: int) -> str:
    if 2000 <= y <= 2009:
        return int_to_words(y)
    if 1100 <= y <= 2099:
        hi, lo = divmod(y, 100)
        return int_to_words(hi) + " " + ("hundred" if lo == 0 else ("oh " + ONES[lo] if lo < 10 else int_to_words(lo)))
    return int_to_words(y)


def digits_words(s: str) -> str:
    return " ".join(ONES[int(c)] for c in s if c.isdigit())


def number_words(s: str) -> str:
    s = s.replace(",", "")
    if "." in s:
        whole, frac = s.split(".", 1)
        return (int_to_words(int(whole or "0")) + " point " + digits_words(frac)).strip()
    if len(s) >= 7 or (len(s) > 1 and s.startswith("0")):
        return digits_words(s)  # identifiers and codes read digit by digit
    return int_to_words(int(s))


ABBREV = [
    (r"\be\.g\.", "for example"), (r"\bi\.e\.", "that is"), (r"\betc\.", "et cetera"), (r"\bvs\b\.?", "versus"),
    (r"\bapprox\.", "approximately"), (r"\bDr\.(?=\s+[A-Z])", "Doctor"), (r"\bMr\.", "Mister"), (r"\bMrs\.", "Missus"),
    (r"\bMs\.", "Miz"), (r"\bApt\.?(?=\s)", "Apartment"), (r"\bSt\.?(?=\s*,|\s+\d|\s*$)", "Street"),
    (r"\bAve\.?(?=\s|,)", "Avenue"), (r"\bOTP\b", "one-time passcode"), (r"\bPIN\b", "pin"), (r"\bASAP\b", "as soon as possible"),
    (r"\bID\b", "I D"), (r"\bFAQ\b", "F A Q"), (r"\bno\.(?=\s*\d)", "number"), (r"\bw/(?=\s)", "with"),
    (r"~\s?(?=\$?\d)", "about "),
] + [(rf"\b{a}\.?(?=\s+\d)", full) for a, full in (("Mon", "Monday"), ("Tues?", "Tuesday"), ("Wed", "Wednesday"),
      ("Thu(?:rs?)?", "Thursday"), ("Fri", "Friday"), ("Sat", "Saturday"), ("Sun", "Sunday"))]
SCALE = {"K": "thousand", "M": "million", "B": "billion", "bn": "billion", "thousand": "thousand",
         "million": "million", "billion": "billion"}
UNITS = [("mg", "milligrams"), ("ml", "milliliters"), ("kg", "kilograms"), ("km", "kilometers"), ("GB", "gigabytes"),
         ("MB", "megabytes"), ("hrs", "hours"), ("hr", "hour"), ("min", "minutes"), ("ms", "milliseconds")]


def normalize_for_speech(text: str) -> str:
    t = text
    for pat, rep in ABBREV:
        t = re.sub(pat, rep, t)
    t = t.replace("&", " and ").replace("@", " at ").replace("×", " times ")
    # US ZIP codes after a two-letter state code
    t = re.sub(r"\b([A-Z]{2})\s+(\d{5})\b", lambda m: m.group(1) + " " + digits_words(m.group(2)), t)
    # four-digit street numbers read in pairs: 1420 Market St -> fourteen twenty
    t = re.sub(r"\b([1-9]\d)(\d{2})(?=\s+[A-Z][a-z]+\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Lane|Way|Drive)\b)",
               lambda m: int_to_words(int(m.group(1))) + " " + ("hundred" if m.group(2) == "00" else
               ("oh " + ONES[int(m.group(2))]) if m.group(2)[0] == "0" else int_to_words(int(m.group(2)))), t)
    t = re.sub(r"#\s?(?=[A-Z0-9])", "number ", t)
    # ISO dates
    t = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b",
               lambda m: f"{MONTHS[int(m.group(2)) - 1]} {ordinal_words(int(m.group(3)))}, {year_words(int(m.group(1)))}"
               if 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31 else m.group(), t)
    # US-style slash dates 11/19 or 12/12/2026 (month <= 12, day <= 31)
    def slash_date(m: re.Match) -> str:
        mo, dy, yr = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= mo <= 12 and 1 <= dy <= 31):
            return m.group()
        return f"{MONTHS[mo - 1]} {ordinal_words(dy)}" + (f", {year_words(int(yr))}" if yr else "")
    t = re.sub(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/])", slash_date, t)
    # numeric ranges with an en/em dash: $1.95B–$2.05B -> ... to ...
    t = re.sub(r"(?<=[\dKMB])\s?[\u2013\u2014]\s?(?=\$?\d)", " to ", t)
    # money, with optional magnitude: $12.49, $1,250, $1.84B, $3 million
    def money(m: re.Match) -> str:
        num, scale = m.group(1).replace(",", ""), m.group(2)
        if scale:
            return number_words(num) + " " + SCALE[scale] + " dollars"
        whole, _, frac = num.partition(".")
        out = int_to_words(int(whole)) + (" dollar" if whole == "1" else " dollars")
        if len(frac) == 2:
            if int(frac):
                out += " and " + int_to_words(int(frac)) + (" cent" if frac == "01" else " cents")
        elif frac:
            out = number_words(num) + " dollars"
        if whole == "0" and len(frac) == 2 and int(frac):
            out = int_to_words(int(frac)) + (" cent" if frac == "01" else " cents")
        return out
    t = re.sub(r"\$\s?(\d(?:[\d,]*\d)?(?:\.\d+)?)(?:\s?(K|M|B|bn|thousand|million|billion)\b)?", money, t)
    # plain magnitudes on decimals or comma numbers only (so "Suite 12B" is untouched): 1,019.4M
    t = re.sub(r"\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)([KMB])\b",
               lambda m: number_words(m.group(1)) + " " + SCALE[m.group(2)], t)
    # alphanumeric identifiers (need a capital letter and a digit): 4X7-882-19, GRP-00921-A, FY26, Suite 12B
    def spell_group(g: str) -> str:
        parts = re.findall(r"[A-Z]+|[a-z]+|\d+", g)
        out = []
        for part in parts:
            if part.isdigit():
                out.append(int_to_words(int(part)) if len(part) <= 2 and not (len(part) == 2 and part[0] == "0")
                           else digits_words(part))
            elif part.isupper():
                out.append(" ".join(part))
            else:
                out.append(part)
        return " ".join(out)
    def alnum_id(m: re.Match) -> str:
        tok = m.group()
        if re.fullmatch(r"\d+(?:GB|MB|KB|TB)", tok):
            return tok  # left for the unit rule
        return ", ".join(spell_group(g) for g in tok.split("-"))
    t = re.sub(r"\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Z])[A-Za-z0-9]*[A-Z0-9](?:-[A-Za-z0-9]+)*\b", alnum_id, t)
    # digit-only hyphen groups (phone numbers, INV-style leftovers): read digit by digit
    t = re.sub(r"\b((?:\d+-)+\d+)\b(?!\s?%)", lambda m: ", ".join(digits_words(g) for g in m.group(1).split("-")), t)
    t = re.sub(r"(\d(?:[\d,]*\d)?(?:\.\d+)?)\s?%", lambda m: number_words(m.group(1)) + " percent", t)
    # per-unit rates and units after numbers
    t = re.sub(r"/\s?(hr|hour)\b", " per hour", t)
    for u, w in UNITS:
        t = re.sub(rf"(?<=\d)\s?{u}\b", f" {w}", t)
    # times
    t = re.sub(r"\b(\d{1,2}):(\d{2})\s?([AaPp])\.?[Mm]\.?\b",
               lambda m: f"{int_to_words(int(m.group(1)))} {'' if m.group(2) == '00' else (('oh ' + ONES[int(m.group(2))]) if m.group(2)[0] == '0' else int_to_words(int(m.group(2))))} {m.group(3).upper()} M".replace("  ", " "), t)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b",
               lambda m: f"{int_to_words(int(m.group(1)))} {'o clock' if m.group(2) == '00' else (('oh ' + ONES[int(m.group(2))]) if m.group(2)[0] == '0' else int_to_words(int(m.group(2))))}", t)
    # ordinals 1st 2nd 3rd 4th
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: ordinal_words(int(m.group(1))), t)
    # remaining numbers
    t = re.sub(r"(?<![\w.])(\d(?:[\d,]*\d)?(?:\.\d+)?)(?![\w])", lambda m: number_words(m.group(1)), t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


# --------------------------------------------------------------------------- verification
@dataclass(frozen=True)
class PhraseCheck:
    phrase: str
    found: bool
    coverage: float


def phrase_coverage(phrase: str, transcript_words: list[str]) -> float:
    """Fraction of the phrase's words found in order in the transcript."""
    words = normalize_words(phrase)
    if not words:
        return 1.0
    i = found = 0
    for w in words:
        while i < len(transcript_words) and transcript_words[i] != w:
            i += 1
        if i < len(transcript_words):
            found += 1
            i += 1
        else:
            break
    return found / len(words)


def check_critical_phrases(critical: list[str], transcript: str, min_coverage: float = 0.8) -> list[PhraseCheck]:
    words = normalize_words(transcript)
    out = []
    for p in critical:
        c = phrase_coverage(normalize_for_speech(p), words)
        out.append(PhraseCheck(p, c >= min_coverage, round(c, 3)))
    return out
