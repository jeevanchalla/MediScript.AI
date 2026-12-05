"""
views/_shared.py
----------------
Pieces used by more than one page:
  * recommendation cards (who the agent suggests, and WHY)
  * the "review before you send" panel: the consent gate that every
    patient-to-professional connection must pass through
"""

from __future__ import annotations

from typing import List, Optional

import streamlit as st

from directory import matching, store
from ui import badge, esc, nav, notice

_DB_READY = "_net_db_ready"


def ensure_db() -> None:
    """Create the network tables once per session."""
    if not st.session_state.get(_DB_READY):
        store.init_db()
        st.session_state[_DB_READY] = True


def role_label(row) -> str:
    return store.ROLES.get(row["role"], row["role"])


def role_badge(row) -> str:
    tone = {"senior_doctor": "ok", "chemist": "info", "intern_doctor": "warn"}.get(row["role"], "plain")
    label = "Intern doctor (supervised)" if row["role"] == "intern_doctor" else role_label(row)
    return badge(label, tone)


def pro_card_html(row, reasons: Optional[List[str]] = None, cautions: Optional[List[str]] = None) -> str:
    """HTML for one professional. Every value from the database is escaped."""
    bits = [b for b in (row["qualification"], row["specialty"]) if b]
    where = ", ".join(b for b in (row["organization"], row["city"]) if b)
    langs = (row["languages"] or "").replace(",", ", ")
    badges = role_badge(row) + " " + badge("Verified by administrator", "ok")
    if row["is_demo"]:
        badges += " " + badge("Demo profile", "bad")
    why = ""
    if reasons:
        why += "<b>Why this match</b><ul>" + "".join(f"<li>{esc(r)}</li>" for r in reasons) + "</ul>"
    if cautions:
        why += "<b>Please note</b><ul>" + "".join(f"<li>{esc(c)}</li>" for c in cautions) + "</ul>"
    return (
        f'<div class="pro"><div class="name">{esc(row["full_name"])}</div>'
        f"<div>{badges}</div>"
        f'<div class="meta">{esc(" - ".join(bits))}</div>'
        f'<div class="meta">{esc(where)}</div>'
        f'<div class="meta">Languages: {esc(langs)}. Usually replies: {esc(row["availability"])}</div>'
        f"{why}</div>"
    )


# ------------------------------------------------------------------
# Recommendations
# ------------------------------------------------------------------

def render_recommendations(need: matching.Need, key_prefix: str, limit: int = 3) -> None:
    """Show the best verified matches with reasons. Choosing one opens the review panel."""
    ensure_db()
    matches = matching.recommend(need, limit=limit)
    if not matches:
        notice(
            "info",
            "No verified professionals are available right now",
            "Try again later, or ask your pharmacist or doctor directly. "
            "If this is urgent call 112 or go to the nearest hospital.",
        )
        return
    st.markdown("#### Suggested professionals")
    st.caption("Ranked by role, language, relevance and current workload. Nothing is sent until you confirm.")
    for m in matches:
        with st.container(border=True):
            left, right = st.columns([4, 1.4], vertical_alignment="center")
            with left:
                st.markdown(pro_card_html(m.professional, m.reasons, m.cautions), unsafe_allow_html=True)
            with right:
                st.button(
                    "Request consultation",
                    key=f"{key_prefix}_req_{m.id}",
                    type="primary",
                    use_container_width=True,
                    on_click=_choose,
                    args=(m.id, need.urgency),
                )


def _choose(pro_id: int, urgency: str = "routine") -> None:
    st.session_state.consult_target = pro_id
    st.session_state.consult_urgency = urgency
    st.session_state.consult_done = None


# ------------------------------------------------------------------
# Review before you send (consent gate)
# ------------------------------------------------------------------

def _cancel() -> None:
    st.session_state.consult_target = None


def render_request_panel(prescription: Optional[dict], default_question: str = "") -> None:
    """Show the consent screen for the chosen professional, or the confirmation after sending."""
    ensure_db()

    done = st.session_state.get("consult_done")
    if done:
        _render_confirmation(done)
        return

    pro_id = st.session_state.get("consult_target")
    if not pro_id:
        return
    pro = store.get_professional(pro_id)
    if pro is None or pro["status"] != store.STATUS_VERIFIED or not pro["accepting"]:
        notice("warning", "This professional is no longer available", "Please choose another person.")
        st.session_state.consult_target = None
        return

    n = st.session_state.get("consult_nonce", 0)   # new widget keys after every send => a fresh form
    with st.container(border=True):
        st.markdown("### Review before you send")
        st.markdown(pro_card_html(pro), unsafe_allow_html=True)
        if pro["role"] == "intern_doctor":
            notice(
                "warning",
                "You are writing to an intern doctor",
                f"Interns practise under supervision ({pro['supervisor_name']}). "
                "For dose changes, side effects or safety questions choose a senior doctor.",
            )

        question = st.text_area(
            "Your question",
            value=st.session_state.get("consult_question") or default_question,
            max_chars=1000,
            height=120,
            help="Describe what you want to know. Do not include your address, phone number or ID numbers.",
            key=f"consult_question_input_{n}",
        )

        meds = (prescription or {}).get("medicines", [])
        chosen: List[dict] = []
        if meds:
            st.markdown("**Share these medicines from your prescription**")
            for i, med in enumerate(meds):
                low = med.get("confidence", "high") != "high"
                label = (
                    f"{med.get('medicine', '?')} - {med.get('dosage', 'not specified')}, "
                    f"{med.get('frequency', 'not specified')}, {med.get('duration', 'not specified')}"
                    + ("  (not confidently read: verify)" if low else "")
                )
                if st.checkbox(label, value=True, key=f"share_med_{n}_{pro_id}_{i}"):
                    chosen.append(
                        {
                            "medicine": med.get("medicine"),
                            "dosage": med.get("dosage"),
                            "frequency": med.get("frequency"),
                            "duration": med.get("duration"),
                            "read_confidence": "verified" if not low else "low - please verify",
                        }
                    )
        else:
            st.caption("No analysed prescription is loaded, so only your question will be shared.")

        c1, c2 = st.columns(2)
        with c1:
            urgency_label = st.radio(
                "How soon do you need a reply?",
                ["Routine (within a day or two)", "Soon (today)"],
                index=1 if st.session_state.get("consult_urgency") == "soon" else 0,
                key=f"consult_urgency_input_{n}",
            )
        with c2:
            alias = st.text_input(
                "Name to use (optional)",
                max_chars=40,
                help="A first name or nickname is enough. Leave blank to stay anonymous.",
                key=f"consult_alias_input_{n}",
            )
        st.caption("Emergency? Call 112 or go to the nearest hospital. Do not wait for an online reply.")

        notice(
            "info",
            "What will be shared",
            "Your question and the medicines ticked above, with the language you chose. "
            "Your prescription photo, phone number and e-mail are never shared.",
        )
        consent = st.checkbox(
            f"I agree to share the information above with {pro['full_name']} for this consultation.",
            key=f"consult_consent_{n}",
        )

        b1, b2 = st.columns([1, 1])
        with b1:
            send = st.button("Send request", type="primary", use_container_width=True, disabled=not consent,
                             key="consult_send")
        with b2:
            st.button("Cancel", use_container_width=True, on_click=_cancel, key="consult_cancel")

        if not consent:
            st.caption("Tick the box above to enable Send request.")

        if send:
            if not question.strip():
                notice("danger", "Add a question first", "The professional needs to know what you want to ask.")
                return
            try:
                ref, code = store.create_consult(
                    pro_id,
                    question,
                    chosen,
                    language=st.session_state.get("language", "English"),
                    urgency="soon" if urgency_label.startswith("Soon") else "routine",
                    patient_alias=alias,
                    topic=(st.session_state.get("consult_topic") or "")[:120],
                )
            except ValueError as exc:
                notice("danger", "The request could not be sent", str(exc))
                return
            st.session_state.consult_done = {"ref": ref, "code": code, "name": pro["full_name"]}
            st.session_state.my_consult = {"ref": ref, "code": code}
            st.session_state.consult_target = None
            st.session_state.consult_nonce = n + 1
            st.session_state.consult_question = ""
            st.rerun()


def _render_confirmation(done: dict) -> None:
    with st.container(border=True):
        notice("success", "Request sent", f"{done['name']} has received your question.")
        st.markdown(
            "**Save these two codes now.** The access code is shown only once. You need both to "
            "read the reply or to close the consultation."
        )
        c1, c2 = st.columns(2)
        c1.markdown("Reference")
        c1.code(done["ref"], language=None)
        c2.markdown("Access code")
        c2.code(done["code"], language=None)
        a, b = st.columns(2)
        a.button("Open my consultation", type="primary", use_container_width=True,
                 on_click=nav.go_to, args=(nav.MY_CONSULTS,), key="goto_consult")
        b.button("Done", use_container_width=True, on_click=_dismiss_done, key="dismiss_done")


def _dismiss_done() -> None:
    st.session_state.consult_done = None
