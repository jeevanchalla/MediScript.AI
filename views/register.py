"""
views/register.py
-----------------
Professional registration for intern doctors, senior doctors and chemists.

A short three-step wizard (one decision per step, progress always visible,
errors written next to the field in plain words). Registration only creates a
PENDING application. A person becomes visible to patients after an
administrator verifies the registration number against the issuing council.
"""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from directory import store
from ui import esc, field_error, notice, page_header, stepper
from views._shared import ensure_db

STATES = [
    "Telangana", "Andhra Pradesh", "Karnataka", "Tamil Nadu", "Kerala", "Maharashtra", "Gujarat",
    "Rajasthan", "Madhya Pradesh", "Uttar Pradesh", "Bihar", "West Bengal", "Odisha", "Delhi",
    "Punjab", "Haryana", "Other",
]

STEP1_KEYS = {"role"}
STEP2_KEYS = {
    "full_name", "qualification", "specialty", "council", "reg_number", "reg_year", "organization",
    "internship_end", "supervisor_name", "supervisor_reg_number",
}
STEP3_KEYS = {
    "email", "phone", "city", "languages", "availability", "bio", "passcode", "passcode_confirm",
    "consent_accuracy", "consent_terms", "consent_directory",
}
LABELS = [
    ("Choose your role", "Doctor or chemist"),
    ("Credentials", "Name and registration"),
    ("Account and consent", "Contact, languages, passcode"),
]


def _reg() -> dict:
    return st.session_state.setdefault("reg", {})


def _go(step: int) -> None:
    st.session_state.reg_step = step


def _restart() -> None:
    for key in ("reg", "reg_step", "reg_done", "reg_errors"):
        st.session_state.pop(key, None)


def _scoped_errors(draft: dict, keys: set) -> dict:
    """Validate the whole draft but report only the fields that belong to this step."""
    return {k: v for k, v in store.validate_registration(draft).items() if k in keys}


def render() -> None:
    ensure_db()
    page_header(
        "Register as a professional",
        "Intern doctors, senior doctors and chemists can join so patients can ask them about their medicines.",
        crumbs=["For doctors and chemists", "Register"],
    )

    done = st.session_state.get("reg_done")
    if done:
        _render_done(done)
        return

    step = st.session_state.setdefault("reg_step", 1)
    stepper(LABELS, current=step - 1)

    if step == 1:
        _step_role()
    elif step == 2:
        _step_credentials()
    else:
        _step_account()


# ------------------------------------------------------------------
# Step 1 - role
# ------------------------------------------------------------------

def _step_role() -> None:
    reg = _reg()
    st.markdown("### Who are you registering as?")
    role = st.radio(
        "Role",
        list(store.ROLES.keys()),
        format_func=lambda r: store.ROLES[r],
        index=list(store.ROLES.keys()).index(reg["role"]) if reg.get("role") in store.ROLES else 0,
        key="reg_role_radio",
        label_visibility="collapsed",
    )
    st.markdown(f'<p class="form-hint">{esc(store.ROLE_HELP[role])}</p>', unsafe_allow_html=True)

    needs = {
        "senior_doctor": [
            "Your medical registration number and the council that issued it",
            "Year of registration (at least 3 years ago)",
            "Where you practise",
        ],
        "intern_doctor": [
            "Your provisional or permanent registration number",
            "Your internship end date",
            "Your supervising doctor's name and registration number",
        ],
        "chemist": [
            "Your pharmacy council registration number",
            "Your qualification (D.Pharm, B.Pharm, M.Pharm or Pharm.D)",
            "The pharmacy or hospital where you work",
        ],
    }[role]
    st.markdown("**Keep these ready**")
    st.markdown("\n".join(f"- {n}" for n in needs))

    notice(
        "info",
        "Patients see you only after verification",
        "An administrator checks your registration number with the issuing council before your profile is listed. "
        "Your phone number and e-mail are never shown to patients.",
    )
    if st.button("Continue", type="primary", key="reg_s1_next"):
        if reg.get("role") != role:
            reg.clear()          # a different role needs different fields: start clean
        reg["role"] = role
        _go(2)
        st.rerun()


# ------------------------------------------------------------------
# Step 2 - credentials
# ------------------------------------------------------------------

def _step_credentials() -> None:
    reg = _reg()
    role = reg.get("role")
    errors = st.session_state.get("reg_errors", {})
    st.markdown(f"### Credentials: {store.ROLES[role]}")

    with st.form("reg_step2"):
        name = st.text_input("Full name (as on your registration)", value=reg.get("full_name", ""),
                             autocomplete="name")
        field_error(errors, "full_name")

        if role == "chemist":
            qualification = st.selectbox("Pharmacy qualification", store.CHEMIST_QUALIFICATIONS,
                                         index=_idx(store.CHEMIST_QUALIFICATIONS, reg.get("qualification")))
            field_error(errors, "qualification")
            specialty = st.selectbox("Practice area", ["Community pharmacy", "Clinical pharmacy"],
                                     index=_idx(["Community pharmacy", "Clinical pharmacy"], reg.get("specialty")))
            council = st.selectbox("Registration council", store.CHEMIST_COUNCILS,
                                   index=_idx(store.CHEMIST_COUNCILS, reg.get("council")))
        else:
            qualification = st.selectbox("Qualification", store.DOCTOR_QUALIFICATIONS,
                                         index=_idx(store.DOCTOR_QUALIFICATIONS, reg.get("qualification")))
            field_error(errors, "qualification")
            specs = [s for s in store.SPECIALTIES if "pharmacy" not in s.lower()]
            specialty = st.selectbox("Specialty or area of interest", specs,
                                     index=_idx(specs, reg.get("specialty")))
            field_error(errors, "specialty")
            council = st.selectbox("Registration council", store.DOCTOR_COUNCILS,
                                   index=_idx(store.DOCTOR_COUNCILS, reg.get("council")))
        field_error(errors, "council")

        reg_number = st.text_input(
            "Registration number" + (" (provisional or permanent)" if role == "intern_doctor" else ""),
            value=reg.get("reg_number", ""), max_chars=24,
            help="Enter it exactly as issued. An administrator will check it with the council.",
        )
        field_error(errors, "reg_number")

        reg_year = None
        if role == "senior_doctor":
            this_year = date.today().year
            reg_year = st.number_input("Year of registration", min_value=1950, max_value=this_year,
                                       value=int(reg.get("reg_year") or this_year - 5), step=1)
            field_error(errors, "reg_year")
        years_exp = st.number_input("Years of experience", min_value=0, max_value=60,
                                    value=int(reg.get("years_exp") or 0), step=1)

        organization = st.text_input(
            "Pharmacy or hospital" if role == "chemist" else "Hospital, clinic or college",
            value=reg.get("organization", ""), max_chars=100,
        )
        field_error(errors, "organization")

        internship_end = supervisor = supervisor_reg = None
        supervisor_council = None
        if role == "intern_doctor":
            internship_end = st.date_input(
                "Internship end date", value=reg.get("internship_end") or date.today() + timedelta(days=180),
                min_value=date.today(),
            )
            field_error(errors, "internship_end")
            supervisor = st.text_input("Supervising doctor's name", value=reg.get("supervisor_name", ""), max_chars=80)
            field_error(errors, "supervisor_name")
            supervisor_reg = st.text_input("Supervisor's registration number",
                                           value=reg.get("supervisor_reg_number", ""), max_chars=24)
            field_error(errors, "supervisor_reg_number")
            supervisor_council = st.selectbox("Supervisor's council", store.DOCTOR_COUNCILS)

        drug_licence = None
        if role == "chemist":
            drug_licence = st.text_input("Retail drug licence number (optional)",
                                         value=reg.get("drug_licence_no", ""), max_chars=30)

        col_back, col_next = st.columns(2)
        back = col_back.form_submit_button("Back", use_container_width=True)
        nxt = col_next.form_submit_button("Continue", type="primary", use_container_width=True)

    if back or nxt:
        reg.update(
            full_name=name, qualification=qualification, specialty=specialty, council=council,
            reg_number=reg_number, reg_year=int(reg_year) if reg_year else None, years_exp=int(years_exp),
            organization=organization, internship_end=internship_end, supervisor_name=supervisor,
            supervisor_reg_number=supervisor_reg, supervisor_council=supervisor_council,
            drug_licence_no=drug_licence,
        )
    if back:
        st.session_state.pop("reg_errors", None)
        _go(1)
        st.rerun()
    if nxt:
        errs = _scoped_errors(reg, STEP2_KEYS)
        if errs:
            st.session_state.reg_errors = errs
            st.rerun()
        st.session_state.pop("reg_errors", None)
        _go(3)
        st.rerun()

    if errors:
        notice("danger", f"Fix {len(errors)} item{'s' if len(errors) != 1 else ''} to continue",
               "Each problem is described under its field.")


# ------------------------------------------------------------------
# Step 3 - account and consent
# ------------------------------------------------------------------

def _step_account() -> None:
    reg = _reg()
    errors = st.session_state.get("reg_errors", {})
    st.markdown("### Account, languages and consent")

    with st.form("reg_step3"):
        email = st.text_input("E-mail", value=reg.get("email", ""), autocomplete="email",
                              help="Used to sign in. Never shown to patients.")
        field_error(errors, "email")
        phone = st.text_input("Mobile number", value=reg.get("phone", ""), max_chars=16, autocomplete="tel",
                              help="10-digit Indian number. Never shown to patients.")
        field_error(errors, "phone")

        c1, c2 = st.columns(2)
        with c1:
            city = st.text_input("City or town", value=reg.get("city", ""), max_chars=60)
            field_error(errors, "city")
        with c2:
            state = st.selectbox("State", STATES, index=_idx(STATES, reg.get("state") or "Telangana"))

        languages = st.multiselect("Languages you can consult in", store.LANGUAGE_OPTIONS,
                                   default=reg.get("languages") or ["English"])
        field_error(errors, "languages")
        availability = st.text_input("When do you usually reply?", value=reg.get("availability", ""),
                                     max_chars=60, placeholder="Mon-Fri 6-9 pm")
        field_error(errors, "availability")
        bio = st.text_area("Short introduction for patients (optional)", value=reg.get("bio", ""),
                           max_chars=400, height=90,
                           help="One or two sentences. Do not include phone numbers or addresses.")
        field_error(errors, "bio")

        st.markdown("**Create a passcode for the Professional Portal**")
        pw = st.text_input("Passcode", type="password", autocomplete="new-password",
                           help="At least 8 characters with a letter and a number.")
        field_error(errors, "passcode")
        pw2 = st.text_input("Confirm passcode", type="password", autocomplete="new-password")
        field_error(errors, "passcode_confirm")

        st.markdown("**Consent**")
        c_acc = st.checkbox("I confirm that the details I entered are accurate and that the registration is mine.")
        field_error(errors, "consent_accuracy")
        c_terms = st.checkbox(
            "I will share general medicine information only. I will not diagnose, prescribe or change a dose "
            "through this platform, and I will tell patients with an emergency to call 112."
        )
        field_error(errors, "consent_terms")
        c_dir = st.checkbox("I agree that my name, role, qualifications, languages and availability are shown to "
                            "patients after verification.")
        field_error(errors, "consent_directory")

        col_back, col_submit = st.columns(2)
        back = col_back.form_submit_button("Back", use_container_width=True)
        submit = col_submit.form_submit_button("Submit application", type="primary", use_container_width=True)

    # Keep non-secret values so a validation error does not wipe the form.
    reg.update(email=email, phone=phone, city=city, state=state, languages=languages,
               availability=availability, bio=bio)
    if back:
        st.session_state.pop("reg_errors", None)
        _go(2)
        st.rerun()
    if submit:
        draft = {**reg, "passcode": pw, "passcode_confirm": pw2, "consent_accuracy": c_acc,
                 "consent_terms": c_terms, "consent_directory": c_dir}
        full = store.validate_registration(draft)
        if full:
            if not any(k in STEP3_KEYS for k in full):
                # a problem from an earlier step: send the person back to fix it
                st.session_state.reg_errors = {k: v for k, v in full.items() if k in STEP2_KEYS}
                _go(2)
                st.rerun()
            st.session_state.reg_errors = {k: v for k, v in full.items() if k in STEP3_KEYS}
            st.rerun()
        new_id, errs = store.register_professional(draft)
        if errs:
            st.session_state.reg_errors = errs
            st.rerun()
        role = reg["role"]
        _restart()
        st.session_state.reg_done = {"id": new_id, "role": role}
        st.rerun()

    if errors:
        notice("danger", f"Fix {len(errors)} item{'s' if len(errors) != 1 else ''} to submit",
               "Each problem is described under its field.")


# ------------------------------------------------------------------
# Done
# ------------------------------------------------------------------

def _render_done(done: dict) -> None:
    notice("success", "Application received",
           f"Your application number is {done['id']}. Registered as: {store.ROLES[done['role']]}.")
    stepper(
        [("Submitted", "Your application is saved"),
         ("Verification", "An administrator checks your registration number with the council"),
         ("Listed", "You become visible to patients and can receive requests")],
        current=1,
    )
    st.markdown(
        "Sign in to the **Professional Portal** with your e-mail and passcode to see your status. "
        "Verification is done by a person, so it can take a few days."
    )
    st.button("Register another professional", on_click=_restart, key="reg_again")


def _idx(options, value) -> int:
    try:
        return list(options).index(value)
    except ValueError:
        return 0
