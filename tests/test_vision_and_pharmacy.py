"""Tests for Vision OCR robustness, Indian prescription parsing, and nearest medical shop finder."""
from PIL import Image
import pytest

from chatbot import agent, vision_ocr
from directory import pharmacy_finder, store
from nlp.medicine_db import clean_display_name, fuzzy_match_medicine, normalize_query
from nlp.rule_based_nlp import parse_prescription_line


class _FakeResp:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = str(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


# ---------- Vision OCR ----------

def test_vision_status_rejects_text_only_gemma3_1b(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(
        vision_ocr.requests,
        "get",
        lambda url, timeout: _FakeResp({"models": [{"name": "gemma3:1b"}]}),
    )
    ok, msg = vision_ocr.vision_status_detail()
    assert not ok
    assert not vision_ocr.is_vision_available()
    assert "no vision model" in msg.lower()


def test_vision_status_accepts_gemma3_4b(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(
        vision_ocr.requests,
        "get",
        lambda url, timeout: _FakeResp({"models": [{"name": "gemma3:4b"}]}),
    )
    ok, msg = vision_ocr.vision_status_detail()
    assert ok
    assert vision_ocr.is_vision_available()
    assert "gemma3:4b" in msg


def test_read_full_prescription_with_layout_handles_think_and_brackets(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(
        vision_ocr.requests,
        "get",
        lambda url, timeout: _FakeResp({"models": [{"name": "gemma3:4b"}]}),
    )
    raw_reply = (
        "<think>Note [1] header is Sai Karuna, ignore it.</think>\n"
        "Here is the list [see notes]:\n"
        '```json\n'
        '[{"medicine": "T. Cabugolin", "dosage": "0.25 mg", "frequency": "twice weekly", "duration": "4 weeks", "y_percent": 26},'
        ' {"medicine": "Dailyshine 60k / Methycal 60k / Devira 60k", "dosage": "60k", "frequency": "weekly once", "duration": "8 weeks", "y_percent": 46},'
        ' {"medicine": "T. Thyronorm", "dosage": "50 mcg", "frequency": "1-0-0", "duration": null, "y_percent": 65}]\n'
        "```"
    )
    monkeypatch.setattr(
        vision_ocr.requests,
        "post",
        lambda url, json, timeout: _FakeResp({"message": {"content": raw_reply}}),
    )
    img = Image.new("RGB", (200, 400), color="white")
    res = vision_ocr.read_full_prescription_with_layout(img)
    assert res is not None and len(res) == 3
    assert res[0]["medicine"] == "T. Cabugolin"
    assert res[0]["y_percent"] == 26.0
    assert res[1]["medicine"] == "Dailyshine 60k / Methycal 60k / Devira 60k"
    assert res[2]["medicine"] == "T. Thyronorm"


# ---------- Medicine DB & Rule-based NLP ----------

def test_t_prefix_stripped_and_thyronorm_confirmed():
    assert normalize_query("T. Thyronorm 50 µg") == "thyronorm"
    assert clean_display_name("T. Cabugolin") == "Cabugolin"
    assert clean_display_name("T-Bact") == "T-Bact"
    assert clean_display_name("Dailyshine 60k / Methycal 60k / Devira 60k") == "Dailyshine 60k / Methycal 60k / Devira 60k"
    match = fuzzy_match_medicine("T. Thyronorm 50 µg")
    assert match["status"] == "confirmed"
    assert match["matched_name"] == "Thyronorm"


def test_rule_based_nlp_handles_ug_60k_and_weekly_frequencies():
    f1 = parse_prescription_line("0.25mg twice weekly 4 weeks")
    assert f1["dosage"] == "0.25 mg"
    assert f1["frequency"] == "Twice weekly"
    assert f1["duration"] == "4 weeks"

    f2 = parse_prescription_line("60k weekly once 8 weeks")
    assert f2["dosage"] == "60k"
    assert f2["frequency"] == "Once weekly"
    assert f2["duration"] == "8 weeks"

    f3 = parse_prescription_line("50 µg 1-0-0")
    assert f3["dosage"] == "50 µg"
    assert f3["frequency"] == "1+0+0 (morning + afternoon + night)"


# ---------- Pharmacy Finder ----------

@pytest.mark.parametrize("text,expected", [
    ("Where can I find all these medicines near Madhapur, Hyderabad?", "Madhapur, Hyderabad"),
    ("nearest medical shop in Jubilee Hills", "Jubilee Hills"),
    ("find pharmacy near 500081", "500081"),
    ("where can I find all medicines", ""),
])
def test_extract_location_from_text(text, expected):
    assert pharmacy_finder.extract_location_from_text(text) == expected


def test_pharmacy_finder_returns_sorted_shops_checklist_and_directory(tmp_path, monkeypatch):
    db_path = str(tmp_path / "net.db")
    store.init_db(db_path)
    store.seed_demo(db_path)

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
                "name": "Local Chemist",
                "named": True,
                "address": "Road 1, Madhapur",
                "distance_km": 0.4,
                "lat": 17.450,
                "lon": 78.392,
                "phone": "",
                "opening_hours": "",
                "is_priority_one_stop": False,
                "maps_url": "https://www.google.com/maps/search/?api=1&query=17.45,78.392",
                "osm_url": "https://www.openstreetmap.org/",
            },
            {
                "name": "Apollo Pharmacy",
                "named": True,
                "address": "Main Rd, Madhapur",
                "distance_km": 0.9,
                "lat": 17.455,
                "lon": 78.395,
                "phone": "",
                "opening_hours": "24/7",
                "is_priority_one_stop": True,
                "maps_url": "https://www.google.com/maps/search/?api=1&query=17.455,78.395",
                "osm_url": "https://www.openstreetmap.org/",
            },
        ],
    )

    rx = {
        "medicines": [
            {"medicine": "Cabugolin", "generic_name": "", "dosage": "0.25 mg", "confidence": "low"},
            {"medicine": "Thyronorm", "generic_name": "Thyroxine", "dosage": "50 mcg", "confidence": "high"},
        ]
    }
    res = pharmacy_finder.find_medical_shops_for_prescription(rx, location="Hyderabad", db_path=db_path)
    assert res["live_lookup_status"] == "ok"
    assert len(res["checklist"]) == 2
    assert res["checklist"][0]["low_confidence"] is True
    assert len(res["nearby_shops"]) == 2
    assert res["directory_chemists"]
    assert "Cabugolin" in res["reply_markdown"]
    assert "Thyronorm" in res["reply_markdown"]
    assert "Apollo Pharmacy" in res["reply_markdown"]


def test_pharmacy_finder_graceful_offline_fallback(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("network blocked")

    monkeypatch.setattr(pharmacy_finder.requests, "get", boom)
    rx = {"medicines": [{"medicine": "Thyronorm", "generic_name": "Thyroxine", "dosage": "50 mcg", "confidence": "high"}]}
    res = pharmacy_finder.find_medical_shops_for_prescription(rx, location="500081", db_path=":memory:")
    assert res["live_lookup_status"] == "geocode_failed"
    assert "google.com/maps" in res["links"]["google_maps"]
    assert "500081" in res["reply_markdown"]


# ---------- Agent Pharmacy Routing ----------

def test_agent_routes_pharmacy_query_without_llm(monkeypatch):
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
                "name": "MedPlus Pharmacy",
                "named": True,
                "address": "Madhapur",
                "distance_km": 0.5,
                "lat": 17.45,
                "lon": 78.39,
                "phone": "",
                "opening_hours": "",
                "is_priority_one_stop": True,
                "maps_url": "https://maps.google.com/?q=17.45,78.39",
                "osm_url": "https://www.openstreetmap.org/",
            }
        ],
    )
    calls = []
    rx = {"medicines": [{"medicine": "Metformin", "generic_name": "Metformin", "dosage": "500 mg", "confidence": "high"}]}
    turn = agent.run_turn(
        "Where can I find all these medicines near Madhapur?",
        rx,
        [{"role": "user", "content": "Where can I find all these medicines near Madhapur?"}],
        "English",
        ask=lambda s, h: calls.append(s) or "",
        build_prompt=lambda p: "SYS",
        validate=lambda r, p: r,
        llm_available=True,
    )
    assert turn.action == "find_pharmacy"
    assert calls == []
    assert turn.pharmacy_result is not None
    assert "MedPlus Pharmacy" in turn.reply


def test_agent_awaiting_location_followup():
    called = {}

    def fake_finder(rx, location=""):
        called["location"] = location
        return {
            "location_query": location,
            "geocoded": None,
            "checklist": [],
            "nearby_shops": [],
            "directory_chemists": [],
            "links": {"google_maps": "https://maps.google.com", "openstreetmap": "https://osm.org"},
            "live_lookup_status": "ok",
            "reply_markdown": f"Shops near {location}",
        }

    turn = agent.run_turn(
        "Madhapur, Hyderabad",
        {"medicines": []},
        [{"role": "user", "content": "Madhapur, Hyderabad"}],
        "English",
        ask=lambda s, h: "",
        build_prompt=lambda p: "SYS",
        validate=lambda r, p: r,
        awaiting_location=True,
        find_pharmacy=fake_finder,
    )
    assert turn.action == "find_pharmacy"
    assert called["location"] == "Madhapur, Hyderabad"


def test_agent_emergency_beats_pharmacy_keywords():
    turn = agent.run_turn(
        "I have chest pain near medical shop",
        {"medicines": []},
        [],
        "English",
        ask=lambda s, h: "",
        build_prompt=lambda p: "SYS",
        validate=lambda r, p: r,
    )
    assert turn.action == "emergency"
    assert "112" in turn.reply


def test_guest_profiles_and_shop_stock_matching(tmp_path):
    db_path = str(tmp_path / "guest.db")
    res = store.seed_guest_profiles(db_path)
    assert res["professionals_added"] == 2
    assert res["medicines_added"] == len(store.GUEST_SHOP_MEDICINES)

    # Idempotent
    res2 = store.seed_guest_profiles(db_path)
    assert res2 == {"professionals_added": 0, "medicines_added": 0}

    pros = store.list_professionals(status="verified", path=db_path)
    doc = next(p for p in pros if p["role"] == "senior_doctor")
    shop = next(p for p in pros if p["role"] == "chemist")
    assert doc["phone"] == "7396188626"
    assert shop["organization"] == "Guest Medical Shop & Pharmacy"

    rx = {
        "medicines": [
            {"medicine": "Cabugolin", "generic_name": "", "dosage": "0.25 mg", "confidence": "low"},
            {"medicine": "Dailyshine 60k / Methycal 60k / Devira 60k", "generic_name": "", "dosage": "60k", "confidence": "low"},
            {"medicine": "Thyronorm", "generic_name": "Thyroxine", "dosage": "50 mcg", "confidence": "high"},
        ]
    }
    finder_res = pharmacy_finder.find_medical_shops_for_prescription(rx, location="", db_path=db_path)
    assert finder_res["directory_chemists"]
    guest_shop = finder_res["directory_chemists"][0]
    assert len(guest_shop["matched_medicines"]) == 3
    assert "3/3 prescribed medicines in stock" in finder_res["reply_markdown"]


def test_validator_preserves_helpful_reply_for_low_confidence_meds():
    from chatbot import validator

    rx = {"medicines": [{"medicine": "Cabugolin", "confidence": "low"}]}
    out = validator.validate_response(
        "Cabugolin (cabergoline) is commonly prescribed twice weekly as written.", rx
    )
    assert "Cabugolin (cabergoline) is commonly prescribed twice weekly" in out
    assert "Please verify" in out
    assert "not medical advice" in out.lower()


def test_llm_client_falls_back_to_hf_when_ollama_unreachable(monkeypatch):
    import requests as req_mod
    from chatbot import llm_client

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("HF_TOKEN", "hf_test_valid_token")

    def offline(*a, **k):
        raise req_mod.ConnectionError("connection refused")

    monkeypatch.setattr(llm_client.requests, "post", offline)
    monkeypatch.setattr(llm_client.requests, "get", offline)
    monkeypatch.setattr(llm_client, "_ask_hf", lambda s, h, model=None: "Helpful ChatGPT-style answer")

    assert llm_client.is_llm_available() is True
    assert llm_client.ask_llm("SYS", [{"role": "user", "content": "hi"}]) == "Helpful ChatGPT-style answer"
