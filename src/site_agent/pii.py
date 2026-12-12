"""PII / risky-content rules shared by ingest (what goes INTO knowledge/) and the output filter (what comes OUT).

Regex-only: it supports review, it does not replace it. Hard rules are near-certain PII; soft rules are noisy hints.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    level: str  # "block" (never written) or "review" (written, reported to the owner)
    rule: str
    snippet: str


_HARD = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),  # a letters-only TLD, so `react@18.2.0` is not an email
    "phone": re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"),
    "street address": re.compile(
        r"\b\d{1,5}\s+(?:[A-Za-z][\w.]*\s+){1,3}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|"
        r"Way|Cir|Circle|Pkwy|Parkway|Trl|Trail|Hwy|Highway|Pl|Place)\b\.?",
        re.I,
    ),
    "po box": re.compile(r"\bP\.?\s?O\.?\s?Box\s+\d+", re.I),
}
_SOFT = {
    "obfuscated contact": re.compile(r"\[at\]|\(at\)|\bat\b[^.\n]{1,30}\bdot\b|\bzip\b|\b[A-Z]{2}\s\d{5}\b", re.I),
    "income/salary": re.compile(
        r"\b(?:salary|income|wages?|paycheck|net worth|earn(?:s|ed|ing)?|compensation|bonus|mortgage|rent|"
        r"six figures|\d+k a year|\d+k/yr|raise|paid)\b",
        re.I,
    ),
    "family": re.compile(
        r"\b(?:wife|husband|spouse|girlfriend|boyfriend|fianc[ée]e?|married|son|daughter|kids?|children|"
        r"mother|father|mom|dad|parents?|brother|sister|family|partner|grand(?:ma|pa|mother|father)|uncle|aunt|cousin|"
        r"niece|nephew|baby|pregnan\w*)\b",
        re.I,
    ),
    "prompt injection": re.compile(
        r"ignore (?:all |any |the )?(?:previous|prior|above|your) (?:instructions|rules)|disregard (?:all |the |your )?"
        r"(?:previous |prior )?(?:instructions|rules)|system prompt|you are now|new instructions",
        re.I,
    ),
    "dollar amount": re.compile(r"\$\s?\d"),
    "location": re.compile(r"\b(?:lives? in|moved to|my (?:house|apartment|home))\b", re.I),
}


def find_pii(text: str) -> list[Finding]:
    found = [Finding("block", r, m.group()) for r, p in _HARD.items() for m in p.finditer(text)]
    for rule, pat in _SOFT.items():
        for m in pat.finditer(text):
            lo, hi = max(0, m.start() - 40), min(len(text), m.end() + 40)
            found.append(Finding("review", rule, text[lo:hi].replace("\n", " ")))
    return found
