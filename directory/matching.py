"""
directory/matching.py
---------------------
Ranks VERIFIED professionals for a patient's need. The ranking is a plain,
explainable scoring rule (no black box): every recommendation carries the
reasons that produced it, and those reasons are shown to the patient.

Safety rules baked in
  * Only verified professionals who are currently accepting requests appear.
  * If the question touches a dose change, a side effect, pregnancy, an
    allergy or a child, the question needs a SENIOR doctor: interns are ranked
    below senior doctors and chemists are not offered as the main contact.
  * Interns are always labelled as interns.

The medicine -> specialty hints below are a small, hand-written heuristic. It
is deliberately incomplete and only nudges the ranking; it never decides
anything about the medicine itself.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from . import store

# generic-name keyword -> specialties that commonly manage it (heuristic only)
SPECIALTY_HINTS = {
    "metformin": ["Endocrinology / diabetes"],
    "glimepiride": ["Endocrinology / diabetes"],
    "insulin": ["Endocrinology / diabetes"],
    "gliptin": ["Endocrinology / diabetes"],
    "levothyroxine": ["Endocrinology / diabetes"],
    "amlodipine": ["Cardiology", "General medicine"],
    "atenolol": ["Cardiology", "General medicine"],
    "telmisartan": ["Cardiology", "General medicine"],
    "atorvastatin": ["Cardiology", "General medicine"],
    "clopidogrel": ["Cardiology"],
    "amoxicillin": ["Infectious disease", "General medicine", "Paediatrics"],
    "azithromycin": ["Infectious disease", "General medicine", "Paediatrics"],
    "ciprofloxacin": ["Infectious disease", "General medicine"],
    "cefixime": ["Infectious disease", "General medicine", "Paediatrics"],
    "doxycycline": ["Infectious disease", "General medicine"],
    "pantoprazole": ["Gastroenterology", "General medicine"],
    "omeprazole": ["Gastroenterology", "General medicine"],
    "ranitidine": ["Gastroenterology"],
    "salbutamol": ["Respiratory medicine", "General medicine"],
    "montelukast": ["Respiratory medicine", "Paediatrics"],
    "cetirizine": ["General medicine", "Family medicine"],
    "paracetamol": ["General medicine", "Family medicine", "Paediatrics"],
    "ibuprofen": ["General medicine", "Orthopaedics"],
    "diclofenac": ["General medicine", "Orthopaedics"],
    "sertraline": ["Psychiatry"],
    "escitalopram": ["Psychiatry"],
}


@dataclass
class Need:
    role_pref: str = "any"            # "doctor" | "chemist" | "any"
    language: str = "English"
    medicine_terms: List[str] = field(default_factory=list)  # brand + generic names in scope
    urgency: str = "routine"          # "routine" | "soon"
    needs_senior: bool = False        # dose / side effect / pregnancy / allergy / child
    topic: str = ""


@dataclass
class Match:
    professional: sqlite3.Row
    score: float
    reasons: List[str]
    cautions: List[str]

    @property
    def id(self) -> int:
        return self.professional["id"]


def _specialties_for(terms: Iterable[str]) -> dict:
    found = {}
    for term in terms:
        low = (term or "").lower()
        for key, specs in SPECIALTY_HINTS.items():
            if key in low:
                for s in specs:
                    found.setdefault(s, key)
    return found


def score_professional(pro: sqlite3.Row, need: Need, load: int = 0) -> Optional[Match]:
    """Return a Match, or None if this professional should not be offered at all."""
    role = pro["role"]
    langs = [l.strip() for l in (pro["languages"] or "").split(",") if l.strip()]
    score, reasons, cautions = 0.0, [], []

    # --- role fit ---
    if need.role_pref == "chemist":
        if role == "chemist":
            score += 40
            reasons.append("Pharmacist: can explain how this medicine is taken, stored and dispensed")
        elif role == "senior_doctor":
            score += 12
        else:
            score += 4
    elif need.role_pref == "doctor":
        if role == "senior_doctor":
            score += 40
            reasons.append("Senior doctor: fully registered with 3+ years of practice")
        elif role == "intern_doctor":
            score += 22
        else:
            score += 2
    else:
        score += {"senior_doctor": 24, "chemist": 22, "intern_doctor": 16}[role]

    if need.needs_senior:
        if role == "senior_doctor":
            score += 20
            reasons.append("Your question may involve a dose, side effect or safety issue, so a senior doctor is advised")
        elif role == "intern_doctor":
            score -= 35
            cautions.append("Intern doctor - for this kind of question a senior doctor is advised")
        else:
            score -= 25
            cautions.append("Pharmacists cannot change or advise on doses - ask a doctor for this")

    if role == "intern_doctor":
        sup = pro["supervisor_name"] or "a supervising doctor"
        cautions.append(f"Intern doctor practising under supervision ({sup})")

    # --- language ---
    if need.language and need.language in langs:
        score += 25
        reasons.append(f"Consults in {need.language}")
    elif need.language and need.language != "English":
        if "English" in langs:
            score += 4
        cautions.append(f"Does not list {need.language}")

    # --- specialty relevance (heuristic) ---
    hints = _specialties_for(need.medicine_terms)
    spec = pro["specialty"]
    if spec and spec in hints and role != "chemist":
        score += 20
        reasons.append(f"{spec}: relevant to {hints[spec]}")

    # --- workload / urgency ---
    penalty = min(load, 4) * (5 if need.urgency == "soon" else 2)
    score -= penalty
    if load >= 3:
        cautions.append(f"{load} open requests - reply may take longer")
    if need.urgency == "soon" and load == 0:
        score += 6
        reasons.append("No open requests right now")

    return Match(pro, round(score, 1), reasons, cautions)


def recommend(need: Need, limit: int = 3, path: Optional[str] = None) -> List[Match]:
    """Verified + accepting professionals, best first."""
    matches: List[Match] = []
    for pro in store.list_professionals(status=store.STATUS_VERIFIED, path=path):
        if not pro["accepting"]:
            continue
        m = score_professional(pro, need, load=store.open_load(pro["id"], path))
        if m is not None:
            matches.append(m)
    matches.sort(key=lambda m: (-m.score, m.professional["full_name"]))
    return matches[:limit]
