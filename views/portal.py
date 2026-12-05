"""
views/portal.py
---------------
Professional Portal: a registered doctor or chemist signs in, sees the status of
their application, and answers consultation requests.
"""

from __future__ import annotations

import json

import streamlit as st

from directory import store
from ui import badge, esc, notice, page_header
from views._shared import ensure_db, role_badge
from views.consults import STATUS_TEXT, render_thread

STATUS_BANNER = {
    store.STATUS_PENDING: ("info", "Application under review",
                           "An administrator is checking your registration number with the council. "
                           "You will appear to patients once you are verified."),
    store.STATUS_VERIFIED: ("success", "Verified", "Patients can find you and send requests."),
    store.STATUS_REJECTED: ("danger", "Application not approved", ""),
    store.STATUS_SUSPENDED: ("warning", "Account suspended", ""),
}


def _sign_out() -> None:
    st.session_state.pop("pro_id", None)


def render() -> None:
    ensure_db()
    page_header(
        "Professional portal",
        "Sign in to see your application status and reply to patients.",
        crumbs=["For doctors and chemists", "Professional portal"],
    )

    pro_id = st.session_state.get("pro_id")
    if not pro_id:
        _sign_in()
        return
    pro = store.get_professional(pro_id)
    if pro is None:
        _sign_out()
        st.rerun()

    top, out = st.columns([4, 1], vertical_alignment="center")
    with top:
        st.markdown(f"### {esc(pro['full_name'])} &nbsp; {role_badge(pro)}", unsafe_allow_html=True)
    with out:
        st.button("Sign out", on_click=_sign_out, use_container_width=True, key="pro_signout")

    tone, title, body = STATUS_BANNER[pro["status"]]
    notice(tone, title, pro["status_note"] if pro["status"] in (store.STATUS_REJECTED, store.STATUS_SUSPENDED) and pro["status_note"] else body)

    if pro["status"] != store.STATUS_VERIFIED:
        return

    if pro["role"] == "intern_doctor":
        notice("warning", "You are listed as an intern doctor",
               f"Patients are told you practise under supervision ({pro['supervisor_name']}). For dose changes, "
               "side effects or safety questions, advise the patient to see a senior doctor.")
    notice("info", "Reply guidance",
           "Give general information only. Do not diagnose, prescribe or change a dose here. If a patient describes an "
           "emergency, tell them to call 112.")

    accepting = st.toggle("I am accepting new requests", value=bool(pro["accepting"]), key="pro_accepting")
    if accepting != bool(pro["accepting"]):
        store.set_accepting(pro["id"], accepting)
        st.rerun()

    if pro["role"] == "chemist":
        _inventory(pro)

    _inbox(pro)


def _inventory(pro) -> None:
    with st.expander("Medical shop medicine inventory", expanded=False):
        st.caption("Medicines listed as in stock here are shown to patients looking for nearby medical shops.")
        with st.form(f"add_med_{pro['id']}", clear_on_submit=True):
            c1, c2, c3 = st.columns([2, 2, 1.2])
            m_name = c1.text_input("Medicine name", placeholder="e.g. Thyronorm")
            m_gen = c2.text_input("Generic / salt (optional)", placeholder="e.g. Thyroxine")
            m_str = c3.text_input("Strength (optional)", placeholder="e.g. 50 mcg")
            if st.form_submit_button("Add / mark in stock", type="primary"):
                try:
                    store.set_shop_medicine(pro["id"], m_name, m_gen, m_str, in_stock=True)
                    st.rerun()
                except ValueError as exc:
                    notice("danger", "Could not save medicine", str(exc))

        rows = store.list_shop_medicines(pro["id"])
        if rows:
            for r in rows:
                a, b, c = st.columns([3.5, 1.2, 0.8], vertical_alignment="center")
                a.write(
                    f"**{r['medicine_name']}**"
                    + (f" ({r['strength']})" if r["strength"] else "")
                    + (f" — {r['generic_name']}" if r["generic_name"] else "")
                )
                in_stock = bool(r["in_stock"])
                if b.button("In stock" if in_stock else "Out of stock", key=f"tog_med_{r['id']}", use_container_width=True):
                    store.set_shop_medicine(
                        pro["id"], r["medicine_name"], r["generic_name"] or "", r["strength"] or "",
                        in_stock=not in_stock,
                    )
                    st.rerun()
                if c.button("Remove", key=f"del_med_{r['id']}", use_container_width=True):
                    store.remove_shop_medicine(r["id"], pro["id"])
                    st.rerun()
        else:
            st.info("No medicines listed yet.")


def _sign_in() -> None:
    with st.form("pro_login"):
        email = st.text_input("E-mail", autocomplete="username")
        pw = st.text_input("Passcode", type="password", autocomplete="current-password")
        go = st.form_submit_button("Sign in", type="primary")
    if go:
        row, msg = store.authenticate(email, pw)
        if row is None:
            notice("danger", "Could not sign in", msg)
        else:
            st.session_state.pro_id = row["id"]
            st.rerun()
    st.caption("New here? Open **Register as a Professional** in the menu. Forgot your passcode? "
               "Ask the administrator to reset your account.")


def _inbox(pro) -> None:
    st.markdown("### Requests")
    consults = store.consults_for_professional(pro["id"])
    if not consults:
        st.info("No requests yet. When a patient sends a question it appears here.")
        return

    open_n = sum(1 for c in consults if c["status"] in ("requested", "accepted"))
    st.caption(f"{open_n} open, {len(consults) - open_n} finished.")
    for c in consults:
        label, tone = STATUS_TEXT.get(c["status"], (c["status"], "plain"))
        urgent = " - needs a reply today" if c["urgency"] == "soon" and c["status"] == "requested" else ""
        who = c["patient_alias"] or "Anonymous patient"
        with st.expander(f"{c['ref']} - {who}{urgent}", expanded=c["status"] == "requested"):
            st.markdown(f"{badge(label, tone)} {badge('Reply today', 'warn') if c['urgency'] == 'soon' else ''} "
                        f"<span style='color:#54625B'>Language: {esc(c['language'])}</span>", unsafe_allow_html=True)

            shared = json.loads(c["shared_json"])
            st.markdown("**Shared by the patient**")
            if shared.get("medicines"):
                st.dataframe(
                    [{"Medicine": m.get("medicine"), "Dose": m.get("dosage"), "Frequency": m.get("frequency"),
                      "Duration": m.get("duration"), "Read quality": m.get("read_confidence")}
                     for m in shared["medicines"]],
                    hide_index=True, use_container_width=True,
                )
                if any("low" in str(m.get("read_confidence", "")) for m in shared["medicines"]):
                    notice("warning", "Some medicine names were read with low confidence",
                           "The patient's prescription was read by software. Confirm names with the patient before advising.")
            else:
                st.caption("No medicines were shared.")

            render_thread(c["id"], "professional", pro["full_name"], f"pro{c['id']}",
                          closed=c["status"] in ("closed", "declined"))

            if c["status"] == "requested":
                a, d = st.columns(2)
                if a.button("Accept request", type="primary", key=f"acc_{c['id']}", use_container_width=True):
                    store.set_consult_status(c["id"], "accepted")
                    store.post_message(c["id"], "system", f"{pro['full_name']} accepted your request.")
                    st.rerun()
                if d.button("Decline", key=f"dec_{c['id']}", use_container_width=True):
                    store.set_consult_status(c["id"], "declined")
                    store.post_message(c["id"], "system", f"{pro['full_name']} could not take this request.")
                    st.rerun()
            elif c["status"] == "accepted":
                with st.form(f"reply_{c['id']}", clear_on_submit=True):
                    text = st.text_area("Your reply", max_chars=1500, height=110, key=f"reply_text_{c['id']}")
                    r, x = st.columns([3, 1])
                    send = r.form_submit_button("Send reply", type="primary")
                    close = x.form_submit_button("Close")
                if send:
                    try:
                        store.post_message(c["id"], "professional", text)
                        st.rerun()
                    except ValueError as exc:
                        notice("danger", "Reply not sent", str(exc))
                if close:
                    store.set_consult_status(c["id"], "closed")
                    store.post_message(c["id"], "system", f"{pro['full_name']} closed this consultation.")
                    st.rerun()
