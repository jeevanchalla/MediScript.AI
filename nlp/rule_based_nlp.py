"""
rule_based_nlp.py
------------------
Extracts dosage, frequency, and duration from recognized prescription text
using simple regex rules and a standard medical-abbreviation dictionary.

New in v2:
  * Bangladeshi / South-Asian dose patterns such as "1+0+1" or "1-1-1"
    (morning + afternoon + night). Bengali digits (১+০+১) are converted first.
  * parse_prescription_line() also returns "pattern" (e.g. "1+0+1") or None.

Runs on text produced further upstream (CRNN + fuzzy matching) - it never
looks at the image directly.
"""

import re

FREQUENCY_ABBREVIATIONS = {
    "od": "Once daily",
    "bd": "Twice daily",
    "bid": "Twice daily",
    "tds": "Three times daily",
    "tid": "Three times daily",
    "qid": "Four times daily",
    "hs": "At bedtime",
    "sos": "As needed",
    "stat": "Immediately",
}

_BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

DOSAGE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mg|g|ml|mcg|µg|μg|ug|iu|k\b)",
    re.IGNORECASE,
)
DURATION_PATTERN = re.compile(r"(\d+)\s*(days?|weeks?|months?)", re.IGNORECASE)
# morning + afternoon + night, e.g. 1+0+1, 1-1-1, 0+0+1, 1/2+0+1/2 is NOT supported on purpose
DOSE_PATTERN = re.compile(r"(?<![\d.])([0-3](?:\.5)?)\s*[+\-]\s*([0-3](?:\.5)?)\s*[+\-]\s*([0-3](?:\.5)?)(?![\d.])")

_PHRASE_FREQUENCIES = [
    (re.compile(r"\btwice\s+weekly\b|\bweekly\s+twice\b", re.IGNORECASE), "Twice weekly"),
    (re.compile(r"\bonce\s+(?:a\s+)?week\b|\bonce\s+weekly\b|\bweekly\s+once\b", re.IGNORECASE), "Once weekly"),
    (re.compile(r"\bonce\s+daily\b|\bonce\s+a\s+day\b", re.IGNORECASE), "Once daily"),
    (re.compile(r"\btwice\s+daily\b|\btwice\s+a\s+day\b", re.IGNORECASE), "Twice daily"),
    (re.compile(r"\b(?:thrice|three\s+times)\s+(?:daily|a\s+day)\b", re.IGNORECASE), "Three times daily"),
    (re.compile(r"\bfour\s+times\s+(?:daily|a\s+day)\b", re.IGNORECASE), "Four times daily"),
    (re.compile(r"\balternate\s+days?\b", re.IGNORECASE), "Alternate days"),
    (re.compile(r"\bat\s+bedtime\b|\bevery\s+night\b", re.IGNORECASE), "At bedtime"),
]


def _prepare(text: str) -> str:
    return (text or "").translate(_BENGALI_DIGITS)


def extract_dosage(text: str):
    match = DOSAGE_PATTERN.search(_prepare(text))
    if not match:
        return None
    amount, unit = match.group(1), match.group(2)
    if unit.lower() == "k":
        return f"{amount}k"
    return f"{amount} {unit}"


def extract_pattern(text: str):
    """Returns e.g. '1+0+1' (morning+afternoon+night) or None."""
    match = DOSE_PATTERN.search(_prepare(text))
    return "+".join(match.groups()) if match else None


def extract_frequency(text: str):
    text = _prepare(text)
    for token in re.findall(r"[A-Za-z]+", text):
        expansion = FREQUENCY_ABBREVIATIONS.get(token.lower())
        if expansion:
            return expansion
    for pattern, label in _PHRASE_FREQUENCIES:
        if pattern.search(text):
            return label
    pattern = extract_pattern(text)
    if pattern:
        return f"{pattern} (morning + afternoon + night)"
    return None


def extract_duration(text: str):
    match = DURATION_PATTERN.search(_prepare(text))
    return f"{match.group(1)} {match.group(2)}" if match else None


def parse_prescription_line(text: str) -> dict:
    """
    text: recognized text for one prescription line, e.g.
    "Napa 500 mg BD 5 days" or "Napa 500 mg 1+0+1 5 days".
    """
    return {
        "dosage": extract_dosage(text),
        "frequency": extract_frequency(text),
        "duration": extract_duration(text),
        "pattern": extract_pattern(text),
    }
