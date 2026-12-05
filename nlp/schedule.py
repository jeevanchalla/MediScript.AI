"""
schedule.py
-----------
Turns the frequency text of each medicine into a simple "what is written on
the prescription" table for the Patient Guide page.

It only re-arranges what the prescription already says. It never invents
timings: "Twice daily" is shown as 2 times/day, not assigned to morning/night,
because the doctor's intended times are not written in that abbreviation.
Only explicit patterns like 1+0+1 fill the Morning / Afternoon / Night columns.
"""

import re

from nlp.rule_based_nlp import DOSE_PATTERN, _prepare

_TIMES_PER_DAY = {
    "once daily": "1",
    "twice daily": "2",
    "three times daily": "3",
    "four times daily": "4",
    "at bedtime": "1 (bedtime)",
    "as needed": "Only when needed",
    "immediately": "Immediately (once)",
}


def _dose_cell(value: str) -> str:
    return "—" if value in ("0", "0.0") else value


def build_schedule(medicines: list) -> list:
    """medicines: list of dicts with 'medicine', 'dosage', 'frequency', 'duration'."""
    rows = []
    for med in medicines:
        freq = _prepare(str(med.get("frequency") or ""))
        row = {
            "Medicine": med.get("medicine") or "Unknown",
            "Strength": med.get("dosage") if med.get("dosage") not in (None, "Not specified") else "Not written",
            "Times per day": "Not written",
            "Morning": "—",
            "Afternoon": "—",
            "Night": "—",
            "For how long": med.get("duration") if med.get("duration") not in (None, "Not specified") else "Not written",
        }

        pattern = DOSE_PATTERN.search(freq)
        if pattern:
            morning, afternoon, night = pattern.groups()
            row["Morning"], row["Afternoon"], row["Night"] = (
                _dose_cell(morning), _dose_cell(afternoon), _dose_cell(night)
            )
            total = sum(1 for v in (morning, afternoon, night) if float(v) > 0)
            row["Times per day"] = str(total)
        else:
            for text, times in _TIMES_PER_DAY.items():
                if text in freq.lower():
                    row["Times per day"] = times
                    break
        rows.append(row)
    return rows
