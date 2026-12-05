"""
ui/nav.py
---------
Single source of truth for navigation: page names, their section, and the
sidebar renderer. Pages are grouped by who uses them (information architecture
that mirrors the user's goal, not the code structure).
"""

from __future__ import annotations

import streamlit as st

from .theme import nav_section

HOME = "Home"
ANALYZER = "Prescription Analyzer"
VERIFY = "Verification"
GUIDE = "Patient Guide"
ASSISTANT = "AI Assistant"
FIND = "Find a Professional"
MY_CONSULTS = "My Consultations"
MEDICINES = "Medicine Database"
HISTORY = "Prescription History"
LEARNING = "Learning Center"
ABOUT = "About"
REGISTER = "Register as a Professional"
PORTAL = "Professional Portal"
ADMIN = "Admin Console"

SECTIONS = [
    ("Patients and families", [HOME, ANALYZER, VERIFY, GUIDE, ASSISTANT, FIND, MY_CONSULTS]),
    ("Reference", [MEDICINES, HISTORY, LEARNING, ABOUT]),
    ("For doctors and chemists", [REGISTER, PORTAL, ADMIN]),
]
ALL_PAGES = [p for _, pages in SECTIONS for p in pages]


def go_to(page: str) -> None:
    """Button callback (callbacks may safely change widget-controlled state)."""
    st.session_state.nav = page


def render_sidebar_nav() -> str:
    """Draw grouped navigation; return the active page name."""
    if st.session_state.get("nav") not in ALL_PAGES:
        st.session_state.nav = HOME
    current = st.session_state.nav
    for title, pages in SECTIONS:
        nav_section(title)
        for page in pages:
            st.button(
                page,
                key=f"navbtn_{page}",
                type="primary" if page == current else "secondary",
                use_container_width=True,
                on_click=go_to,
                args=(page,),
                help=None,
            )
    return st.session_state.nav
