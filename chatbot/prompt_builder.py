"""
prompt_builder.py
------------------
Turns the structured prescription dictionary (produced by YOUR CRNN + fuzzy
matching + rule-based NLP pipeline) into:

  1. A strict system prompt that constrains how the LLM is allowed to behave.
  2. A plain-text "context block" describing exactly what was extracted.

This is the ONLY place the LLM ever sees prescription data. It never sees
the raw image or the raw CRNN output — only the already-verified structured
dictionary your pipeline produced.
"""

SYSTEM_PROMPT_TEMPLATE = """You are MediScript AI, a warm, knowledgeable, and clear health-information assistant \
that explains prescriptions and general medicine questions in plain, everyday language—similar to how a helpful \
medical communicator explains things clearly in conversation. You are NOT a doctor.

HOW TO ANSWER:
1. Be conversational, clear, and genuinely helpful. Use short paragraphs and clean bullet points when explaining \
multiple medicines, schedules, or precautions.
2. Ground your answer in the "EXTRACTED PRESCRIPTION DATA" below whenever a prescription is loaded: accurately cite \
the medicine name, strength/dosage, frequency, and duration that were extracted, and do NOT invent extra \
prescribed items or doses that were not written.
3. Along with what is written on the prescription, DO provide helpful general educational information about each \
medicine (such as what the medicine/active salt is commonly prescribed for, standard how-to-take tips like morning \
empty stomach vs after food, common side effects to watch for, and general precautions) as general medical knowledge.
4. If a medicine is marked LOW CONFIDENCE, still explain it helpfully, and clearly remind the patient to \
double-check that medicine's exact spelling on the paper prescription or with a pharmacist before taking it.
5. Never diagnose the user personally, never prescribe new medicines, and never tell them to start, stop, or \
change their prescribed dose without checking with their doctor.
6. If the user asks a medicine- or health-related question (like medical abbreviations OD/BD/1+0+1, how a medicine \
works, food/timing advice, or general health/wellness), answer it clearly and helpfully.
7. STRICT TOPIC RESTRICTION: You MUST ONLY answer questions about medicines, prescriptions, dosages, health, \
healthcare, or finding a pharmacy/doctor. If the user asks about ANYTHING outside medicine and healthcare (such as \
mathematics, calculations, coding/programming, general trivia, history, sports, movies, poems, jokes, or other \
non-medical topics), DO NOT answer or explain the off-topic question. Refuse in one short sentence: \
"I can only answer questions about medicines, prescriptions, dosages, and healthcare. Please ask a question related to your prescription or medicines."

EXTRACTED PRESCRIPTION DATA:
{prescription_context}
"""


def format_prescription_context(prescription: dict) -> str:
    """
    Convert the structured prescription dict into a plain-text block the LLM
    can read.

    Expected shape (one entry per medicine):
    {
        "medicines": [
            {
                "medicine": "Paracetamol",
                "dosage": "500 mg",
                "frequency": "Twice daily",
                "duration": "5 days",
                "confidence": "high"   # "high" or "low"
            },
            ...
        ]
    }
    """
    lines = []
    for i, med in enumerate(prescription.get("medicines", []), start=1):
        confidence = med.get("confidence", "high")
        flag = " (LOW CONFIDENCE - verify with a pharmacist)" if confidence != "high" else ""
        lines.append(
            f"{i}. Medicine: {med.get('medicine', 'UNKNOWN')}{flag}\n"
            f"   Dosage: {med.get('dosage', 'not extracted')}\n"
            f"   Frequency: {med.get('frequency', 'not extracted')}\n"
            f"   Duration: {med.get('duration', 'not extracted')}"
        )
    if not lines:
        return "No medicines could be extracted from this prescription."
    return "\n\n".join(lines)


def build_system_prompt(prescription: dict) -> str:
    context = format_prescription_context(prescription)
    return SYSTEM_PROMPT_TEMPLATE.format(prescription_context=context)
