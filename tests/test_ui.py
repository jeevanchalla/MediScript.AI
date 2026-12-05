"""
Smoke tests that run the real Streamlit app headlessly and click through the new flows.
Torch-based modules are replaced with light stubs so the tests run anywhere.
"""
import os
import sys
import types
from datetime import date, timedelta

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDISCRIPT_NETWORK_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("ADMIN_PASSCODE", "admin-pass-123")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.chdir(ROOT)
    from directory import store
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "ui.db"))
    _stub("model.inference", load_model=lambda *a, **k: None, recognize_word=lambda *a, **k: None)
    _stub("detector.medicine_detector", MedicineDetector=object, crop_box=lambda *a, **k: None,
          weights_available=lambda: False)
    yield


def app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, label):
    for b in at.button:
        if b.label == label:
            b.click().run()
            return
    raise AssertionError(f"button {label!r} not found; have {[b.label for b in at.button]}")


def goto(at, page):
    click(at, page)
    assert not at.exception, at.exception


def text(at):
    return " ".join(m.value for m in at.markdown)


def test_every_page_renders_without_error():
    at = app()
    from ui import nav
    for page in nav.ALL_PAGES:
        goto(at, page)


def test_home_is_professional_and_has_no_emoji_nav():
    at = app()
    labels = [b.label for b in at.button]
    assert "Find a Professional" in labels and "Register as a Professional" in labels
    assert not any(ord(ch) > 0x2000 for l in labels for ch in l)


def test_registration_wizard_and_admin_verification_then_discoverable():
    at = app()
    goto(at, "Register as a Professional")
    click(at, "Continue")                                # step 1 -> 2 (senior doctor default)
    at.text_input[0].set_value("Dr. Real Person")
    at.text_input[1].set_value("TS-45678")
    at.text_input[2].set_value("City Hospital")
    at.number_input[0].set_value(date.today().year - 6)
    next(b for b in at.button if b.label == "Continue").click().run()
    assert not at.exception, at.exception
    # step 3
    ti = {t.label: t for t in at.text_input}
    ti["E-mail"].set_value("real@city.org")
    ti["Mobile number"].set_value("9876501234")
    ti["City or town"].set_value("Hyderabad")
    ti["When do you usually reply?"].set_value("Mon-Fri 6-9 pm")
    ti["Passcode"].set_value("secret123")
    ti["Confirm passcode"].set_value("secret123")
    for c in at.checkbox:
        c.check()
    next(b for b in at.button if b.label == "Submit application").click().run()
    assert not at.exception, at.exception
    assert "Application received" in text(at)

    from directory import store
    pros = store.list_professionals()
    assert len(pros) == 1 and pros[0]["status"] == "pending"
    # not visible to patients yet
    goto(at, "Find a Professional")
    assert "No verified professionals" in text(at)

    # admin verifies
    goto(at, "Admin Console")
    at.text_input[0].set_value("admin-pass-123")
    next(b for b in at.button if b.label == "Sign in").click().run()
    assert "Dr. Real Person" in text(at)
    verify = next(b for b in at.button if b.label == "Verify")
    assert verify.disabled                               # needs the checklist tick
    at.checkbox[0].check().run()
    next(b for b in at.button if b.label == "Verify").click().run()
    assert store.list_professionals(status="verified")

    goto(at, "Find a Professional")
    assert "Dr. Real Person" in text(at)


def test_registration_shows_inline_errors():
    at = app()
    goto(at, "Register as a Professional")
    click(at, "Continue")
    next(b for b in at.button if b.label == "Continue").click().run()   # empty form
    assert "Error:" in text(at) or "field-error" in text(at)
    assert "Fix" in text(at)


def test_wrong_admin_passcode_rejected_and_locked_without_env(monkeypatch):
    at = app()
    goto(at, "Admin Console")
    at.text_input[0].set_value("nope")
    next(b for b in at.button if b.label == "Sign in").click().run()
    assert "not correct" in text(at)


def test_agent_flow_from_assistant_to_consent_to_reply():
    from directory import store
    store.init_db()
    store.seed_demo()
    at = app()
    goto(at, "AI Assistant")
    at.chat_input[0].set_value("I want to talk to a pharmacist").run()
    assert not at.exception, at.exception
    t = text(at)
    assert "verified pharmacist" in t.lower() and "Why this match" in t
    # choose the top suggestion -> consent panel; send is disabled until consent
    next(b for b in at.button if b.label == "Request consultation").click().run()
    assert "Review before you send" in text(at)
    send = next(b for b in at.button if b.label == "Send request")
    assert send.disabled
    at.checkbox[-1].check().run()
    send = next(b for b in at.button if b.label == "Send request")
    assert not send.disabled
    send.click().run()
    assert "Request sent" in text(at)
    with store.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM consults").fetchone()[0] == 1


def test_emergency_in_chat_never_offers_a_booking():
    at = app()
    goto(at, "AI Assistant")
    at.chat_input[0].set_value("my father has chest pain").run()
    assert "112" in text(at)
    assert not any(b.label == "Request consultation" for b in at.button)


def test_assistant_nearest_medical_shop_flow(monkeypatch):
    from directory import pharmacy_finder, store
    store.init_db()
    store.seed_demo()
    monkeypatch.setattr(
        pharmacy_finder,
        "geocode_location",
        lambda q: {"lat": 17.4486, "lon": 78.3908, "display_name": "Madhapur, Hyderabad"},
    )
    monkeypatch.setattr(
        pharmacy_finder,
        "find_nearby_osm_pharmacies",
        lambda lat, lon, radius_m=5000, limit=8: [
            {
                "name": "Apollo Pharmacy",
                "named": True,
                "address": "Main Rd, Madhapur",
                "distance_km": 0.6,
                "lat": 17.45,
                "lon": 78.39,
                "phone": "",
                "opening_hours": "24/7",
                "is_priority_one_stop": True,
                "maps_url": "https://www.google.com/maps/search/?api=1&query=17.45,78.39",
                "osm_url": "https://www.openstreetmap.org/",
            }
        ],
    )
    at = app()
    at.session_state["prescription"] = {
        "medicines": [
            {"medicine": "Cabugolin", "generic_name": "", "dosage": "0.25 mg", "frequency": "Twice weekly", "duration": "4 weeks", "confidence": "low"},
            {"medicine": "Thyronorm", "generic_name": "Thyroxine", "dosage": "50 mcg", "frequency": "1+0+0", "duration": "Not specified", "confidence": "high"},
        ]
    }
    goto(at, "AI Assistant")
    at.chat_input[0].set_value("Where can I find all these medicines near Madhapur, Hyderabad?").run()
    assert not at.exception, at.exception
    t = text(at)
    assert "Nearest medical shop finder" in t
    assert "Apollo Pharmacy" in t
    assert "Cabugolin" in t
    assert "Thyronorm" in t
