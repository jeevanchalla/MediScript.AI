"""
views/admin.py
--------------
Admin Console: verify or reject professional applications, suspend accounts,
load/remove demo data, review the audit log.

Access: set ADMIN_PASSCODE in .env. Without it the console stays locked
(there is deliberately no default password).
"""

from __future__ import annotations

import hmac
import os

import streamlit as st

from directory import store
from ui import badge, esc, notice, page_header
from views._shared import ensure_db, role_badge


def _sign_out() -> None:
    st.session_state.pop("is_admin", None)


def render() -> None:
    ensure_db()
    page_header("Admin console", "Verify professionals before patients can see them.",
                crumbs=["For doctors and chemists", "Admin console"])

    secret = os.environ.get("ADMIN_PASSCODE", "")
    if not secret:
        notice("warning", "The admin console is locked",
               "Set ADMIN_PASSCODE in your .env file (a long random phrase), restart the app, and sign in here.")
        return

    if not st.session_state.get("is_admin"):
        with st.form("admin_login"):
            pw = st.text_input("Admin passcode", type="password")
            go = st.form_submit_button("Sign in", type="primary")
        if go:
            if hmac.compare_digest(pw.encode(), secret.encode()):
                st.session_state.is_admin = True
                st.rerun()
            notice("danger", "Could not sign in", "The passcode is not correct.")
        return

    st.button("Sign out", on_click=_sign_out, key="admin_signout")
    tabs = st.tabs(["Pending review", "Verified", "Demo data and housekeeping", "Audit log"])

    with tabs[0]:
        pending = store.list_professionals(status=store.STATUS_PENDING)
        st.caption(f"{len(pending)} waiting.")
        if not pending:
            st.info("Nothing to review.")
        for p in pending:
            _review_card(p)

    with tabs[1]:
        for p in store.list_professionals(status=store.STATUS_VERIFIED):
            with st.container(border=True):
                st.markdown(f"**{esc(p['full_name'])}** {role_badge(p)} {badge('Demo', 'bad') if p['is_demo'] else ''}",
                            unsafe_allow_html=True)
                st.caption(f"{p['specialty'] or ''} - {p['organization'] or ''} - {p['city'] or ''}")
                if not p["is_demo"] and st.button("Suspend", key=f"susp_{p['id']}"):
                    store.set_status(p["id"], store.STATUS_SUSPENDED, "Suspended by administrator", "admin")
                    st.rerun()
        for p in store.list_professionals(status=store.STATUS_SUSPENDED):
            st.markdown(f"Suspended: **{esc(p['full_name'])}**", unsafe_allow_html=True)
            if st.button("Reinstate", key=f"rein_{p['id']}"):
                store.set_status(p["id"], store.STATUS_VERIFIED, "Reinstated", "admin")
                st.rerun()

    with tabs[2]:
        notice("info", "Demo profiles are for demonstrations only",
               "They are marked 'Demo profile' everywhere and nobody can sign in to them. Remove them before real use.")
        a, b = st.columns(2)
        if a.button("Load demo professionals", key="demo_load"):
            st.success(f"Added {store.seed_demo()} demo profiles.")
        if b.button("Remove demo professionals", key="demo_remove"):
            st.success(f"Removed {store.remove_demo()} demo profiles.")
        if st.button("Load guest doctor (7396188626) & guest medical shop", key="guest_load"):
            res = store.seed_guest_profiles()
            st.success(
                f"Guest setup complete: added {res['professionals_added']} profile(s) "
                f"and {res['medicines_added']} medical shop medicine(s)."
            )
        st.divider()
        days = st.number_input("Delete closed consultations older than (days)", 1, 365, 30)
        if st.button("Delete old consultations", key="purge"):
            st.success(f"Deleted {store.purge_closed(int(days))} consultations.")

    with tabs[3]:
        with store.connect() as c:
            rows = c.execute("SELECT ts, actor, action, detail FROM audit_log ORDER BY id DESC LIMIT 200").fetchall()
        st.dataframe([dict(r) for r in rows], hide_index=True, use_container_width=True)


def _review_card(p) -> None:
    with st.container(border=True):
        st.markdown(f"### {esc(p['full_name'])} &nbsp; {role_badge(p)}", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.markdown(
                f"**Registration**: {esc(p['reg_number'])}<br>**Council**: {esc(p['council'])}<br>"
                f"**Year**: {esc(p['reg_year'] or '-')}<br>**Qualification**: {esc(p['qualification'])}<br>"
                f"**Specialty**: {esc(p['specialty'] or '-')}",
                unsafe_allow_html=True,
            )
        with right:
            extra = ""
            if p["role"] == "intern_doctor":
                extra = (f"<br>**Supervisor**: {esc(p['supervisor_name'])} ({esc(p['supervisor_reg_number'])})"
                         f"<br>**Internship ends**: {esc(p['internship_end'])}")
            if p["role"] == "chemist" and p["drug_licence_no"]:
                extra = f"<br>**Drug licence**: {esc(p['drug_licence_no'])}"
            st.markdown(
                f"**Works at**: {esc(p['organization'])}, {esc(p['city'])}<br>"
                f"**Languages**: {esc(p['languages'])}<br>**Applied**: {esc(p['created_at'][:10])}{extra}",
                unsafe_allow_html=True,
            )
        checked = st.checkbox(
            "I checked this registration number and name against the issuing council's public register.",
            key=f"chk_{p['id']}",
        )
        note = st.text_input("Note (required when rejecting)", key=f"note_{p['id']}", max_chars=200)
        a, b = st.columns(2)
        if a.button("Verify", type="primary", disabled=not checked, key=f"ver_{p['id']}", use_container_width=True):
            store.set_status(p["id"], store.STATUS_VERIFIED, note or "Verified", "admin")
            st.rerun()
        if b.button("Reject", key=f"rej_{p['id']}", use_container_width=True):
            if not note.strip():
                notice("danger", "Add a note", "Say why the application is not approved so the person can fix it.")
            else:
                store.set_status(p["id"], store.STATUS_REJECTED, note, "admin")
                st.rerun()
