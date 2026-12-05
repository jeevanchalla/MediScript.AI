"""
views/assistant.py
------------------
AI Assistant page: the strict prescription chatbot, now run through the
semi-agent (chatbot/agent.py). When the agent decides a person is needed it
shows ranked, verified professionals; the patient confirms before anything is sent.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chatbot import agent
from chatbot.llm_client import ask_llm, is_llm_available
from chatbot.prompt_builder import build_system_prompt
from chatbot.validator import validate_response
from directory import matching, pharmacy_finder
from ui import badge, esc, notice, page_header
from views._shared import ensure_db, render_recommendations, render_request_panel


def _clean_history(messages: list) -> list:
    """The model API accepts only role + content."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def _dismiss() -> None:
    st.session_state.agent_proposal = None
    st.session_state.consult_target = None


def _dismiss_pharmacy() -> None:
    st.session_state.pharmacy_result = None
    st.session_state.open_pharmacy_finder = False
    st.session_state.awaiting_location = False


def _ask_chemist_stock(pro_id: int, checklist: list) -> None:
    names = ", ".join(item["medicine"] for item in checklist) if checklist else "my prescribed medicines"
    st.session_state.consult_target = pro_id
    st.session_state.consult_urgency = "soon"
    st.session_state.consult_done = None
    st.session_state.consult_topic = "Medicine availability check"
    st.session_state.consult_question = (
        f"Hello, do you currently have all of these medicines available in your medical shop: {names}?"
    )


def _render_pharmacy_finder(prescription: dict) -> None:
    """Interactive nearest medical shop panel backed by directory/pharmacy_finder.py."""
    res = st.session_state.get("pharmacy_result")
    with st.container(border=True):
        h_left, h_right = st.columns([4, 1], vertical_alignment="center")
        with h_left:
            st.markdown("### Nearest medical shop finder")
            st.caption(
                "Enter your area, city, or 6-digit PIN code to find nearby pharmacies for all medicines on your prescription."
            )
        with h_right:
            st.button("Close", on_click=_dismiss_pharmacy, key="pharm_close", use_container_width=True)

        c_loc, c_btn = st.columns([3.2, 1], vertical_alignment="bottom")
        with c_loc:
            loc_input = st.text_input(
                "Your area, city, or PIN code",
                value=st.session_state.get("user_location", ""),
                placeholder="e.g. Madhapur, Hyderabad  or  500081",
                key="pharm_loc_input",
            )
        with c_btn:
            search_clicked = st.button("Find shops", type="primary", use_container_width=True, key="pharm_search_btn")

        if search_clicked:
            st.session_state.user_location = loc_input.strip()
            with st.spinner("Searching nearby medical shops..."):
                res = pharmacy_finder.find_medical_shops_for_prescription(
                    prescription, location=st.session_state.user_location
                )
            st.session_state.pharmacy_result = res
            st.session_state.awaiting_location = (res["live_lookup_status"] == "no_location")

        if res is None:
            res = pharmacy_finder.find_medical_shops_for_prescription(
                prescription, location=st.session_state.get("user_location", "")
            )
            st.session_state.pharmacy_result = res

        checklist = res.get("checklist") or []
        if checklist:
            st.markdown("**Prescription medicine checklist**")
            for item in checklist:
                gen = (
                    f" — generic: *{esc(item['generic_name'])}*"
                    if item["generic_name"] and item["generic_name"].lower() != item["medicine"].lower()
                    else ""
                )
                dose = f" ({esc(item['dosage'])})" if item["dosage"] else ""
                flag = f" {badge('Verify spelling', 'warn')}" if item["low_confidence"] else ""
                st.markdown(f"- **{esc(item['medicine'])}**{dose}{gen}{flag}", unsafe_allow_html=True)

        shops = res.get("nearby_shops") or []
        status = res.get("live_lookup_status")
        if status == "ok" and shops:
            place = (res.get("geocoded") or {}).get("display_name") or res.get("location_query")
            st.markdown(f"**Nearby pharmacies near {esc(place)}**")
            map_df = pd.DataFrame([{"lat": s["lat"], "lon": s["lon"]} for s in shops])
            st.map(map_df, zoom=13)
            for idx, shop in enumerate(shops):
                with st.container(border=True):
                    left, right = st.columns([3.5, 1.2], vertical_alignment="center")
                    with left:
                        priority = (
                            f" {badge('Hospital / 24x7 / Chain', 'ok')}"
                            if shop.get("is_priority_one_stop")
                            else ""
                        )
                        st.markdown(
                            f"**{idx + 1}. {esc(shop['name'])}** · **{shop['distance_km']:.1f} km**{priority}",
                            unsafe_allow_html=True,
                        )
                        details = []
                        if shop.get("address"):
                            details.append(shop["address"])
                        if shop.get("opening_hours"):
                            details.append(f"Hours: {shop['opening_hours']}")
                        if shop.get("phone"):
                            details.append(f"Phone: {shop['phone']}")
                        if details:
                            st.caption(" · ".join(details))
                    with right:
                        st.link_button("Directions", shop["maps_url"], use_container_width=True)
            st.caption(
                "Note: Map listings do not expose live shop inventory. Larger hospital or chain pharmacies "
                "are highlighted as most likely to stock all medicines in one visit."
            )
        elif status == "geocode_failed":
            notice(
                "warning",
                "Location not found",
                f"Could not resolve '{res.get('location_query')}'. Try adding your city name or a 6-digit PIN code.",
            )
        elif status == "lookup_unavailable":
            notice(
                "info",
                "Live pharmacy map lookup unavailable",
                "Open the direct map search below to view medical shops near you.",
            )
        elif status == "no_shops_in_radius":
            notice(
                "info",
                "No tagged pharmacies within 10 km on OpenStreetMap",
                "Use Google Maps search below for full local listings.",
            )

        links = res.get("links") or {}
        if links:
            l1, l2 = st.columns(2)
            l1.link_button("Search on Google Maps", links["google_maps"], use_container_width=True)
            l2.link_button("Search on OpenStreetMap", links["openstreetmap"], use_container_width=True)

        chemists = res.get("directory_chemists") or []
        if chemists:
            st.markdown("**Medical shops & verified pharmacists in MediScript**")
            for ch in chemists:
                with st.container(border=True):
                    c1, c2 = st.columns([3.5, 1.3], vertical_alignment="center")
                    with c1:
                        loc_badge = f" {badge('Location match', 'ok')}" if ch["location_matched"] else ""
                        demo_badge = f" {badge('Demo', 'bad')}" if ch["is_demo"] else ""
                        matched_meds = ch.get("matched_medicines") or []
                        stock_badge = ""
                        if checklist and ch.get("total_stocked"):
                            tone = "ok" if len(matched_meds) == len(checklist) else ("warn" if matched_meds else "plain")
                            stock_badge = f" {badge(f'{len(matched_meds)}/{len(checklist)} in stock', tone)}"
                        where = ", ".join(p for p in (ch["city"], ch["state"]) if p)
                        st.markdown(
                            f"**{esc(ch['organization'])}** ({esc(ch['full_name'])}){stock_badge}{loc_badge}{demo_badge}",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"{where} · {ch['availability']}")
                        if matched_meds:
                            names = ", ".join(
                                f"{m['stocked_as']} ({m['strength']})" if m.get("strength") else m["stocked_as"]
                                for m in matched_meds
                            )
                            st.caption(f"In stock for your prescription: {names}")
                        if ch.get("stocked_list"):
                            with st.expander(f"View all {ch['total_stocked']} stocked medicines"):
                                st.dataframe(
                                    pd.DataFrame(ch["stocked_list"]).rename(
                                        columns={
                                            "medicine_name": "Medicine",
                                            "generic_name": "Generic",
                                            "strength": "Strength",
                                        }
                                    ),
                                    hide_index=True,
                                    use_container_width=True,
                                )
                    with c2:
                        st.button(
                            "Ask about stock",
                            key=f"pharm_ask_{ch['id']}",
                            use_container_width=True,
                            on_click=_ask_chemist_stock,
                            args=(ch["id"], checklist),
                        )


def render(prescription: dict) -> None:
    ensure_db()
    page_header(
        "AI assistant",
        "Ask about your prescription, find the nearest medical shop for your medicines, or connect with a verified doctor or pharmacist.",
        crumbs=["Patients and families", "AI assistant"],
    )

    meds = prescription.get("medicines", [])
    if meds:
        head_l, head_r = st.columns([3.2, 1.4], vertical_alignment="center")
        with head_l:
            st.markdown("### Current prescription")
        with head_r:
            if st.button("Find nearest medical shop", use_container_width=True, key="assist_open_pharm"):
                st.session_state.open_pharmacy_finder = True
                if st.session_state.get("user_location"):
                    st.session_state.pharmacy_result = pharmacy_finder.find_medical_shops_for_prescription(
                        prescription, location=st.session_state["user_location"]
                    )
        for med in meds:
            ok = med.get("confidence") == "high"
            st.markdown(
                f"{badge('Read confidently' if ok else 'Please verify', 'ok' if ok else 'warn')} "
                f"**{esc(med.get('medicine'))}** - {esc(med.get('dosage', 'Not specified'))}, "
                f"{esc(med.get('frequency', 'Not specified'))}, {esc(med.get('duration', 'Not specified'))}",
                unsafe_allow_html=True,
            )
    else:
        notice("info", "No prescription loaded",
               "Analyse a prescription first so answers are based on it. You can still ask for a doctor, pharmacist, or nearby medical shop.")

    if st.session_state.get("open_pharmacy_finder") or st.session_state.get("pharmacy_result"):
        _render_pharmacy_finder(prescription)

    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("steps"):
                with st.expander("What the assistant did"):
                    st.markdown("\n".join(f"- {s}" for s in msg["steps"]))

    proposal = st.session_state.get("agent_proposal")
    if proposal:
        render_request_panel(prescription, default_question=proposal["question"])
        if not st.session_state.get("consult_target") and not st.session_state.get("consult_done"):
            render_recommendations(proposal["need"], key_prefix="assist")
            st.button("Not now", on_click=_dismiss, key="assist_dismiss")
    elif st.session_state.get("consult_target") or st.session_state.get("consult_done"):
        render_request_panel(prescription)

    text = st.chat_input(
        "Ask about your prescription, 'where can I find all these medicines?', or 'talk to a doctor'"
    )
    if not text:
        return

    st.session_state.messages.append({"role": "user", "content": text})
    with st.spinner("Thinking..."):
        turn = agent.run_turn(
            text, prescription, _clean_history(st.session_state.messages),
            st.session_state.get("language", "English"),
            ask=ask_llm, build_prompt=build_system_prompt, validate=validate_response,
            llm_available=is_llm_available(),
            user_location=st.session_state.get("user_location", ""),
            awaiting_location=st.session_state.get("awaiting_location", False),
        )
    st.session_state.messages.append({"role": "assistant", "content": turn.reply, "steps": turn.steps})
    if turn.action == "find_pharmacy" and turn.pharmacy_result is not None:
        st.session_state.pharmacy_result = turn.pharmacy_result
        st.session_state.open_pharmacy_finder = True
        if turn.pharmacy_result.get("location_query"):
            st.session_state.user_location = turn.pharmacy_result["location_query"]
        st.session_state.awaiting_location = (
            turn.pharmacy_result.get("live_lookup_status") == "no_location"
        )
        st.session_state.agent_proposal = None
    elif turn.action == "propose_connection" and turn.need:
        st.session_state.agent_proposal = {"need": turn.need, "question": text}
        st.session_state.consult_question = text
        st.session_state.consult_topic = turn.reason
        st.session_state.consult_target = None
        st.session_state.consult_done = None
        st.session_state.awaiting_location = False
    elif turn.action == "emergency":
        st.session_state.agent_proposal = None
        st.session_state.awaiting_location = False
    else:
        st.session_state.awaiting_location = False
    st.rerun()
