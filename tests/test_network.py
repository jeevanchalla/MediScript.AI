"""Tests for the professional network: validation, storage, matching, privacy rules."""
from datetime import date, timedelta

import pytest

from directory import store, matching


@pytest.fixture()
def db(tmp_path):
    path = str(tmp_path / "net.db")
    store.init_db(path)
    return path


def doctor_data(**over):
    d = dict(
        role="senior_doctor", full_name="Dr. Test Person", email="t@hospital.org", phone="+91 98765 43210",
        passcode="abcd1234", passcode_confirm="abcd1234", languages=["English", "Telugu"], city="Hyderabad",
        availability="Mon-Fri 6-9 pm", reg_number="TS-12345", council="Telangana State Medical Council",
        qualification="MD", specialty="General medicine", organization="Test Hospital",
        reg_year=date.today().year - 8, years_exp=8, bio="Hello",
        consent_accuracy=True, consent_terms=True, consent_directory=True,
    )
    d.update(over)
    return d


def intern_data(**over):
    d = doctor_data(
        role="intern_doctor", email="i@college.edu", reg_year=None, supervisor_name="Dr. Boss",
        supervisor_reg_number="TS-99999", internship_end=date.today() + timedelta(days=90),
    )
    d.update(over)
    return d


def chemist_data(**over):
    d = doctor_data(
        role="chemist", email="c@pharmacy.in", qualification="B.Pharm", specialty=None,
        council="Telangana State Pharmacy Council", reg_year=None, organization="Test Pharmacy",
    )
    d.update(over)
    return d


# ---------- validation ----------

def test_valid_registrations_pass():
    assert store.validate_registration(doctor_data()) == {}
    assert store.validate_registration(intern_data()) == {}
    assert store.validate_registration(chemist_data()) == {}


@pytest.mark.parametrize("field,value,key", [
    ("email", "not-an-email", "email"),
    ("phone", "12345", "phone"),
    ("passcode", "short1", "passcode"),
    ("passcode", "onlyletters", "passcode"),
    ("reg_number", "!!", "reg_number"),
    ("languages", [], "languages"),
    ("consent_terms", False, "consent_terms"),
    ("full_name", "Al", "full_name"),
])
def test_invalid_fields_report_the_right_key(field, value, key):
    d = doctor_data(**{field: value})
    if field == "passcode":
        d["passcode_confirm"] = value
    assert key in store.validate_registration(d)


def test_passcode_mismatch():
    assert "passcode_confirm" in store.validate_registration(doctor_data(passcode_confirm="different9"))


def test_senior_needs_three_years_since_registration():
    errs = store.validate_registration(doctor_data(reg_year=date.today().year - 1))
    assert "reg_year" in errs and "intern" in errs["reg_year"].lower()


def test_intern_needs_future_end_date_and_supervisor():
    assert "internship_end" in store.validate_registration(intern_data(internship_end=date.today() - timedelta(days=1)))
    assert "supervisor_name" in store.validate_registration(intern_data(supervisor_name=""))
    assert "supervisor_reg_number" in store.validate_registration(intern_data(supervisor_reg_number="x"))


def test_phone_normalisation():
    assert store.normalise_phone("+91 98765-43210") == "9876543210"
    assert store.normalise_phone("09876543210") == "9876543210"


# ---------- registration + auth ----------

def test_register_creates_pending_not_listed(db):
    pid, errs = store.register_professional(doctor_data(), db)
    assert pid and not errs
    assert store.get_professional(pid, db)["status"] == "pending"
    assert store.list_professionals(status="verified", path=db) == []


def test_duplicate_email_rejected(db):
    store.register_professional(doctor_data(), db)
    pid, errs = store.register_professional(doctor_data(), db)
    assert pid is None and "email" in errs


def test_passcode_is_hashed_not_stored(db):
    pid, _ = store.register_professional(doctor_data(), db)
    row = store.get_professional(pid, db)
    assert "abcd1234" not in (row["pass_hash"] + row["pass_salt"])
    assert len(row["pass_hash"]) == 64


def test_login_and_lockout(db):
    store.register_professional(doctor_data(), db)
    row, msg = store.authenticate("T@Hospital.org", "abcd1234", db)
    assert row is not None
    for _ in range(5):
        r, m = store.authenticate("t@hospital.org", "wrong", db)
        assert r is None
    r, m = store.authenticate("t@hospital.org", "abcd1234", db)
    assert r is None and "Too many" in m          # correct passcode is refused while locked


def test_login_message_does_not_reveal_unknown_email(db):
    _, m1 = store.authenticate("nobody@x.org", "whatever1", db)
    store.register_professional(doctor_data(), db)
    _, m2 = store.authenticate("t@hospital.org", "wrong", db)
    assert m1 == m2


# ---------- consults ----------

def verified(db, data):
    pid, errs = store.register_professional(data, db)
    assert pid, errs
    store.set_status(pid, "verified", "ok", "admin", db)
    return pid


def test_cannot_request_unverified_professional(db):
    pid, _ = store.register_professional(doctor_data(), db)
    with pytest.raises(ValueError):
        store.create_consult(pid, "q", [], path=db)


def test_consult_roundtrip_and_access_code(db):
    pid = verified(db, doctor_data())
    ref, code = store.create_consult(pid, "Can I take it with food?", [{"medicine": "Paracetamol"}], path=db)
    assert store.open_consult_as_patient(ref, code, db) is not None
    assert store.open_consult_as_patient(ref, "WRONGCODE", db) is None
    assert store.open_consult_as_patient("MS-NOPE00", code, db) is None
    row = store.open_consult_as_patient(ref.lower(), code.lower(), db)   # case-insensitive entry
    assert row is not None
    store.post_message(row["id"], "professional", "Yes, with food.", db)
    assert [m["sender"] for m in store.messages(row["id"], db)] == ["patient", "professional"]


def test_access_code_not_stored_in_clear(db):
    pid = verified(db, doctor_data())
    ref, code = store.create_consult(pid, "q", [], path=db)
    with store.connect(db) as c:
        row = c.execute("SELECT * FROM consults WHERE ref=?", (ref,)).fetchone()
    assert code not in str(dict(row))


def test_closed_consult_rejects_messages(db):
    pid = verified(db, doctor_data())
    ref, code = store.create_consult(pid, "q", [], path=db)
    cid = store.open_consult_as_patient(ref, code, db)["id"]
    store.set_consult_status(cid, "closed", db)
    with pytest.raises(ValueError):
        store.post_message(cid, "patient", "hello?", db)


def test_shared_payload_never_contains_contact_details(db):
    pid = verified(db, doctor_data())
    ref, code = store.create_consult(pid, "q", [{"medicine": "X"}], patient_alias="Ravi", path=db)
    row = store.open_consult_as_patient(ref, code, db)
    blob = str(dict(row))
    assert "9876543210" not in blob and "t@hospital.org" not in blob


def test_purge_closed(db):
    pid = verified(db, doctor_data())
    ref, code = store.create_consult(pid, "q", [], path=db)
    cid = store.open_consult_as_patient(ref, code, db)["id"]
    store.set_consult_status(cid, "closed", db)
    assert store.purge_closed(days=0, path=db) in (0, 1)   # same-second timestamps may not be < cutoff
    with store.connect(db) as c:
        c.execute("UPDATE consults SET updated_at='2000-01-01T00:00:00Z'")
    assert store.purge_closed(days=30, path=db) == 1


def test_demo_seed_idempotent_and_removable(db):
    assert store.seed_demo(db) == 6
    assert store.seed_demo(db) == 0
    assert all(p["is_demo"] for p in store.list_professionals(status="verified", path=db))
    assert store.remove_demo(db) == 6
    assert store.list_professionals(path=db) == []


# ---------- matching ----------

def test_only_verified_and_accepting_are_recommended(db):
    a = verified(db, doctor_data(email="a@x.org"))
    b, _ = store.register_professional(doctor_data(email="b@x.org"), db)      # pending
    c = verified(db, doctor_data(email="c@x.org"))
    store.set_accepting(c, False, db)
    ids = [m.id for m in matching.recommend(matching.Need(), path=db)]
    assert ids == [a]


def test_chemist_ranked_first_for_how_to_take(db):
    d = verified(db, doctor_data(email="d@x.org"))
    c = verified(db, chemist_data(email="c@x.org"))
    top = matching.recommend(matching.Need(role_pref="chemist"), path=db)[0]
    assert top.id == c


def test_safety_question_prefers_senior_over_intern(db):
    i = verified(db, intern_data(email="i@x.org"))
    s = verified(db, doctor_data(email="s@x.org"))
    ranked = matching.recommend(matching.Need(role_pref="doctor", needs_senior=True), path=db)
    assert ranked[0].id == s
    intern_match = next(m for m in ranked if m.id == i)
    assert any("senior doctor is advised" in c for c in intern_match.cautions)


def test_intern_is_always_labelled(db):
    verified(db, intern_data(email="i@x.org"))
    m = matching.recommend(matching.Need(role_pref="doctor"), path=db)[0]
    assert any("Intern doctor practising under supervision" in c for c in m.cautions)


def test_language_and_specialty_boost(db):
    te = verified(db, doctor_data(email="te@x.org", languages=["English", "Telugu"], specialty="General medicine"))
    en = verified(db, doctor_data(email="en@x.org", languages=["English"], specialty="Endocrinology / diabetes"))
    r = matching.recommend(matching.Need(role_pref="doctor", language="Telugu"), path=db)
    assert r[0].id == te
    r = matching.recommend(matching.Need(role_pref="doctor", language="English", medicine_terms=["Metformin"]), path=db)
    assert r[0].id == en and any("Endocrinology" in x for x in r[0].reasons)


def test_every_recommendation_has_reasons_or_cautions(db):
    verified(db, doctor_data(email="a@x.org"))
    for m in matching.recommend(matching.Need(role_pref="doctor"), path=db):
        assert m.reasons or m.cautions
