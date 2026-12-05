"""
validator.py
------------
A lightweight, rule-based safety net that runs AFTER the LLM responds.

Why this exists: a system prompt reduces hallucination but cannot guarantee
it. This module double-checks the LLM's reply against the actual structured
prescription data before it ever reaches the user.

This is deliberately simple - an explainable, rule-based check appropriate
for a student project, not a production-grade NLP validator.
"""

UNCERTAIN_MEDICINE_OVERRIDE = (
    "The medicine name related to your question could not be recognized "
    "with full confidence by the extraction system. Please verify the "
    "original prescription with a pharmacist or healthcare professional "
    "before relying on this information."
)

SAFETY_FOOTER = (
    "\n\n⚠️ This information is based only on what was automatically "
    "extracted from your prescription image. It is not medical advice - "
    "please confirm anything uncertain with a pharmacist or doctor."
)

CAVEAT_PHRASES = ["uncertain", "verify", "could not be recognized", "low confidence", "not confident"]


def get_uncertain_medicines(prescription: dict) -> list:
    return [
        med.get("medicine", "").strip().lower()
        for med in prescription.get("medicines", [])
        if med.get("confidence", "high") != "high" and med.get("medicine")
    ]


def validate_response(response_text: str, prescription: dict) -> str:
    """
    Ensure any low-confidence medicines mentioned in the LLM's reply carry a clear
    verification reminder without discarding the helpful explanation, and append
    a short safety footer.
    """
    lower_response = (response_text or "").lower()
    already_caveats = any(phrase in lower_response for phrase in CAVEAT_PHRASES)

    flagged = [
        med for med in get_uncertain_medicines(prescription)
        if med and med in lower_response
    ]
    prefix = ""
    if flagged and not already_caveats:
        names = ", ".join(m.title() for m in flagged)
        prefix = (
            f"> **Please verify:** *{names}* was not matched in the reference medicine list with full "
            "confidence—double-check the spelling on your original prescription before taking it.\n\n"
        )

    if "not medical advice" in lower_response:
        return prefix + response_text
    if "i can only answer questions about" in lower_response and "medicines" in lower_response:
        return response_text
    return prefix + response_text + SAFETY_FOOTER
