"""
views/consults.py
-----------------
"My Consultations": the patient reopens a consultation with the reference and
access code, reads replies, writes follow-ups and can close it.
"""

from __future__ import annotations

import streamlit as st

from directory import store
from ui import badge, esc, notice, page_header
from views._shared import ensure_db

STATUS_TEXT = {
    "requested": ("Waiting for a reply", "warn"),
    "accepted": ("In progress", "ok"),
    "declined": ("Declined", "bad"),
    "closed": ("Closed", "plain"),
}


def render_thread(consult_id: int, viewer: str, pro_label: str, key_prefix: str, closed: bool) -> None:
    """Chat thread shared by the patient and professional views."""
    for m in store.messages(consult_id):
        role = "user" if m["sender"] == viewer else "assistant"
        who = {"patient": "Patient", "professional": pro_label, "system": "System"}[m["sender"]]
        with st.chat_message(role):
            st.markdown(f"**{esc(who)}** &nbsp; <span style='color:#54625B;font-size:.85rem'>{esc(m['created_at'][:16].replace('T', ' '))} UTC</span>",
                        unsafe_allow_html=True)
            st.text(m["body"])            # st.text: never interprets markdown or HTML from another person
    if closed:
        st.caption("This consultation is closed.")


def render() -> None:
    ensure_db()
    page_header(
        "My consultations",
        "Read replies from a doctor or pharmacist and send follow-up questions.",
        crumbs=["Patients and families", "My consultations"],
    )

    saved = st.session_state.get("my_consult") or {}
    with st.form("open_consult"):
        ref = st.text_input("Reference", value=saved.get("ref", ""), placeholder="MS-XXXXXX", max_chars=12)
        code = st.text_input("Access code", value=saved.get("code", ""), type="password", max_chars=12,
                             help="Shown once when you sent the request.")
        opened = st.form_submit_button("Open consultation", type="primary")

    if opened:
        row = store.open_consult_as_patient(ref, code)
        if row is None:
            st.session_state.pop("my_consult", None)
            notice("danger", "We could not open that consultation",
                   "Check the reference and access code. Both are case-insensitive and have no spaces.")
            return
        st.session_state.my_consult = {"ref": ref.strip().upper(), "code": code.strip().upper()}

    saved = st.session_state.get("my_consult")
    if not saved:
        st.info("Enter the reference and access code you received when you sent your request.")
        return
    row = store.open_consult_as_patient(saved["ref"], saved["code"])
    if row is None:
        return

    label, tone = STATUS_TEXT.get(row["status"], (row["status"], "plain"))
    who = f"{row['pro_name']} ({store.ROLES.get(row['pro_role'])})"
    st.markdown(
        f"### {esc(row['ref'])} &nbsp; {badge(label, tone)}<br><span style='font-size:1rem;font-weight:400'>"
        f"With {esc(who)}</span>",
        unsafe_allow_html=True,
    )
    if row["pro_role"] == "intern_doctor":
        notice("warning", "Intern doctor", f"Replies come from an intern practising under supervision ({row['pro_supervisor']}).")
    if row["status"] == "declined":
        notice("info", "This professional could not take your request",
               "You can choose someone else on the Find a Professional page.")
    notice("warning", "Not a prescription",
           "Replies are general information. Do not change or stop a medicine without speaking to your own doctor. "
           "In an emergency call 112.")

    closed = row["status"] in ("closed", "declined")
    render_thread(row["id"], "patient", row["pro_name"], "patient", closed)

    if not closed:
        with st.form("patient_reply", clear_on_submit=True):
            text = st.text_area("Write a follow-up", max_chars=1000, height=90)
            c1, c2 = st.columns([3, 1])
            send = c1.form_submit_button("Send message", type="primary")
            close = c2.form_submit_button("Close consultation")
        if send:
            try:
                store.post_message(row["id"], "patient", text)
                st.rerun()
            except ValueError as exc:
                notice("danger", "Message not sent", str(exc))
        if close:
            store.set_consult_status(row["id"], "closed")
            store.post_message(row["id"], "system", "The patient closed this consultation.")
            st.rerun()
