"""
views/find.py
-------------
"Find a Professional": the patient describes what they need, the app ranks
verified doctors and chemists and explains each recommendation.
"""

from __future__ import annotations

import streamlit as st

from directory import matching, store
from ui import notice, page_header
from views._shared import ensure_db, render_recommendations, render_request_panel

ROLE_CHOICES = {
    "Pharmacist (how to take, store, missed dose)": "chemist",
    "Doctor (side effects, dose or safety questions)": "doctor",
    "Either is fine": "any",
}
URGENCY_CHOICES = {"Routine (within a day or two)": "routine", "Soon (today)": "soon"}


def render(prescription: dict | None) -> None:
    ensure_db()
    page_header(
        "Find a professional",
        "Ask a verified doctor or pharmacist about your medicines. You choose who, and what is shared.",
        crumbs=["Patients and families", "Find a professional"],
    )

    notice(
        "warning",
        "Emergency?",
        "If someone is very unwell, has trouble breathing, chest pain, swelling of the face or has taken too much "
        "medicine, call 112 or go to the nearest hospital. Do not wait for an online reply.",
    )

    # The consent panel (or confirmation) takes over the page when a person has been chosen.
    if st.session_state.get("consult_target") or st.session_state.get("consult_done"):
        render_request_panel(prescription, default_question=st.session_state.get("consult_question", ""))
        st.divider()

    st.markdown("### What do you need help with?")
    c1, c2 = st.columns(2)
    with c1:
        role_label = st.radio("I would like to speak to", list(ROLE_CHOICES), key="find_role")
    with c2:
        urgency_label = st.radio("How soon do you need a reply?", list(URGENCY_CHOICES), key="find_urgency")

    senior = st.checkbox(
        "My question is about a side effect, a dose change, pregnancy, an allergy, or a child.",
        key="find_senior",
        help="This asks for a senior doctor, because these questions need a fully qualified doctor.",
    )
    role = "doctor" if senior and ROLE_CHOICES[role_label] == "chemist" else ROLE_CHOICES[role_label]

    terms = []
    for med in (prescription or {}).get("medicines", []):
        if med.get("confidence", "high") == "high":
            terms += [med.get("medicine", ""), med.get("generic_name", "") or ""]
    need = matching.Need(
        role_pref=role,
        language=st.session_state.get("language", "English"),
        medicine_terms=[t for t in terms if t],
        urgency=URGENCY_CHOICES[urgency_label],
        needs_senior=senior,
    )

    st.caption(f"Showing professionals who can reply in {need.language} first. Change the language in the sidebar.")
    render_recommendations(need, key_prefix="find")

    with st.expander("How are professionals checked?"):
        st.markdown(
            "- Anyone can apply, but **nobody is listed until an administrator verifies the registration number "
            "with the issuing council.**\n"
            "- Intern doctors are always labelled as interns and practise under a named supervisor.\n"
            "- Professionals cannot see your phone number, e-mail or prescription photo.\n"
            "- They give general information only. They do not diagnose or prescribe through this platform."
        )
