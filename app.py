"""
app.py
------
MediScript AI - Prescription Recognition & Information Assistant (v2)

Run:
    streamlit run app.py

What is new in v2
    - Full-prescription mode: a detector finds every medicine name on the
      photo, the CRNN reads each one (single-word mode is still available).
    - Open vocabulary: medicines that are NOT in the database are never
      rejected or silently "corrected". The reader's text is kept, close
      candidates are offered as suggestions, and a human confirms.
    - Bigger lexicon: any medicine list dropped into lexicon/ is merged in;
      names users add are remembered.
    - Look-alike warnings for medicines with similar names.
    - Patient Guide: what-is-written schedule, plain-language explanation
      in English / Telugu / Hindi / Bangla, large-text mode.
    - Privacy: images are processed in memory and never stored unless the
      user ticks the opt-in "contribute" box; history can be deleted.
"""

import os
import random
import sqlite3
import tempfile
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from dotenv import load_dotenv

from model.inference import load_model, recognize_word
from nlp.medicine_db import (
    add_user_medicine,
    fuzzy_match_medicine,
    generic_of,
    get_medicine_db,
    is_known,
    lexicon_stats,
    search_lexicon,
    clean_display_name,
)
from nlp.rule_based_nlp import parse_prescription_line
from nlp.schedule import build_schedule
from data.extra_data import save_example
from detector.medicine_detector import MedicineDetector, crop_box, weights_available

from chatbot.prompt_builder import build_system_prompt
from ui import inject_theme, page_header, notice, footer, nav as navmod
from ui.theme import esc
from views import register as v_register, find as v_find, consults as v_consults, portal as v_portal, admin as v_admin, assistant as v_assistant
from chatbot.llm_client import ask_llm
from chatbot.validator import validate_response
from chatbot.vision_ocr import (
    is_vision_available,
    read_single_crop,
    read_full_prescription_with_layout,
    should_use_fallback,
    vision_status_detail,
)


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

st.set_page_config(
    page_title="MediScript AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = navmod.ALL_PAGES

LANGUAGES = {
    "English": "English",
    "తెలుగు (Telugu)": "Telugu",
    "हिन्दी (Hindi)": "Hindi",
    "বাংলা (Bangla)": "Bangla",
}

KEEP = "__keep__"
MANUAL = "__manual__"


# ============================================================
# THEME (design system lives in ui/theme.py)
# ============================================================

inject_theme(st.session_state.get("large_text", False))


# ============================================================
# DATABASE (prescription history)
# ============================================================

HISTORY_DB = "prescription_history.db"


def init_history_db():
    conn = sqlite3.connect(HISTORY_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prescription_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            image_name TEXT,
            medicine TEXT,
            dosage TEXT,
            frequency TEXT,
            duration TEXT,
            confidence TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def save_history(image_name, medicine, dosage, frequency, duration, confidence):
    conn = sqlite3.connect(HISTORY_DB)
    conn.execute(
        """
        INSERT INTO prescription_history
        (created_at, image_name, medicine, dosage, frequency, duration, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            image_name,
            medicine,
            dosage,
            frequency,
            duration,
            confidence,
        ),
    )
    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(HISTORY_DB)
    rows = conn.execute(
        """
        SELECT created_at, image_name, medicine,
               dosage, frequency, duration, confidence
        FROM prescription_history
        ORDER BY id DESC
        """
    ).fetchall()
    conn.close()
    return rows


def clear_history():
    conn = sqlite3.connect(HISTORY_DB)
    conn.execute("DELETE FROM prescription_history")
    conn.commit()
    conn.close()


init_history_db()


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "recognized_result": None,
    "uploaded_image": None,
    "uploaded_image_name": "uploaded_image",
    "prescription": None,
    "prescription_source": None,
    "messages": [],
    "detected": None,        # list of entries from full-prescription mode
    "annotated": None,
    "analysis_id": "0",
    "language": "English",
    "large_text": False,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def go_to(page_name):
    """Button callback: switch page (callbacks may set the radio's key safely)."""
    st.session_state.nav = page_name


# ============================================================
# MODEL HELPERS
# ============================================================

CHECKPOINT_PATH = "crnn_checkpoint.pth"


@st.cache_resource
def load_crnn():
    if not os.path.exists(CHECKPOINT_PATH):
        return None, None, None
    return load_model(CHECKPOINT_PATH)


@st.cache_resource
def load_detector():
    return MedicineDetector()


def recognize_pil(pil_image, model, idx_to_char, device):
    """Run the CRNN on an in-memory image (temp file is deleted immediately)."""
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        pil_image.convert("RGB").save(path)
        result = recognize_word(path, model, idx_to_char, device)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return result["text"], result["confidence"]


def draw_boxes(image, entries):
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    thickness = max(2, canvas.width // 250)
    for i, entry in enumerate(entries, start=1):
        x1, y1, x2, y2 = entry["box"]
        draw.rectangle([x1, y1, x2, y2], outline="#d73752", width=thickness)
        draw.rectangle([x1, max(0, y1 - 26), x1 + 30, y1], fill="#b21f3a")
        draw.text((x1 + 8, max(0, y1 - 22)), str(i), fill="white")
    return canvas


def _line_box_for_vision(image, y_percent, detections, idx, total):
    """Pick a matching YOLO box (ignoring likely top headers) or synthesize a line band."""
    w, h = image.size
    if y_percent is None:
        step = 60.0 / max(total, 1)
        y_percent = 22.0 + step * (idx + 0.5)

    y_center = (y_percent / 100.0) * h
    best_det = None
    best_dist = float("inf")
    for det in detections or []:
        x1, y1, x2, y2 = det["box"]
        det_center = (y1 + y2) / 2.0
        det_pct = (det_center / max(h, 1)) * 100.0
        # Avoid matching clinic/hospital top headers unless Vision actually placed a medicine there
        if det_pct < 12.0 and y_percent >= 14.0:
            continue
        dist = abs(det_pct - y_percent)
        if dist <= 8.0 and dist < best_dist:
            best_dist = dist
            best_det = det

    if best_det is not None:
        _, y1, _, y2 = best_det["box"]
        pad_y = max(18, int((y2 - y1) * 0.65))
        box = (max(0, int(w * 0.02)), max(0, y1 - pad_y), min(w, int(w * 0.98)), min(h, y2 + pad_y))
        return box, float(best_det["conf"])

    half_band = max(36, int(h * 0.065))
    y1 = max(0, int(y_center - half_band))
    y2 = min(h, int(y_center + half_band))
    if y2 - y1 < 20:
        y1, y2 = 0, h
    box = (max(0, int(w * 0.02)), y1, min(w, int(w * 0.98)), y2)
    return box, 0.85


def _open_pharmacy_finder():
    st.session_state.open_pharmacy_finder = True
    st.session_state.nav = navmod.ASSISTANT


STATUS_LABEL = {
    "confirmed": "✅ Found in medicine list",
    "ambiguous": "⚠️ Could be more than one medicine",
    "suggested": "⚠️ Close to a known medicine - please check",
    "unverified": "❓ Not in medicine list - shown as read",
}


def render_lookalike_warning(match):
    if match.get("lookalikes"):
        names = ", ".join(s["name"] for s in match["lookalikes"])
        st.markdown(
            f"""
            <div class="danger-result">
                <b>Look-alike warning:</b> this name is very similar to
                <b>{names}</b>, which is a different medicine. Double-check
                the spelling on the original prescription.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark" aria-hidden="true">MS</div>
            <div><div class="brand-name">MediScript AI</div>
            <div class="brand-sub">Prescription information</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = navmod.render_sidebar_nav()
    st.divider()
    st.selectbox("Explain in", list(LANGUAGES.keys()), key="language_label")
    st.session_state.language = LANGUAGES[st.session_state.language_label]
    st.toggle("Large text", key="large_text")
    st.caption("Prescription images are processed in memory and not saved unless you choose to contribute a word image.")

# ============================================================
# HOME
# ============================================================

if page == navmod.HOME:

    st.markdown(
        """
        <section class="hero">
            <h1>Understand your prescription. Ask a real professional when it matters.</h1>
            <p>MediScript AI reads a handwritten prescription, lists each medicine with its dose and timing,
            and shows how sure it is. If you still have doubts, it connects you with a verified doctor or pharmacist.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, _ = st.columns([1.2, 1.2, 2])
    c1.button("Analyse a prescription", type="primary", use_container_width=True,
              on_click=go_to, args=(navmod.ANALYZER,), key="home_cta_analyze")
    c2.button("Find a professional", use_container_width=True,
              on_click=go_to, args=(navmod.FIND,), key="home_cta_find")

    st.markdown("### How it works")
    from ui import stepper
    stepper([
        ("Upload", "Take a clear photo of the prescription"),
        ("Review", "See each medicine, dose and timing, and check the flagged ones"),
        ("Ask", "Chat with the assistant about what was extracted"),
        ("Consult", "Connect with a verified doctor or pharmacist if you need one"),
    ])

    st.markdown("### Who it is for")
    col1, col2, col3 = st.columns(3)
    col1.markdown(
        """<section class="card"><h3>Patients and families</h3>
        <p>See what was written and when to take it, in your language, then confirm with a professional.</p></section>""",
        unsafe_allow_html=True)
    col2.markdown(
        """<section class="card"><h3>Doctors and chemists</h3>
        <p>Register, get verified, and answer patients' medicine questions inside the platform.
        Your contact details stay private.</p></section>""",
        unsafe_allow_html=True)
    col3.markdown(
        """<section class="card"><h3>Students</h3>
        <p>Practise reading real handwriting and learn abbreviations such as OD, BD and 1+0+1.</p></section>""",
        unsafe_allow_html=True)

    notice("warning", "Important",
           "This system does not diagnose, prescribe or replace doctors and pharmacists. "
           "Software can misread handwriting: always verify results.")


# ============================================================
# PRESCRIPTION ANALYZER
# ============================================================

elif page == navmod.ANALYZER:

    page_header("Prescription analyzer", "Upload a prescription photo. Every medicine is shown with how confidently it was read.", crumbs=["Patients and families", "Analyzer"])

    mode = st.radio(
        "What are you uploading?",
        [
            "📄 Full prescription photo (find all medicines)",
            "✂️ Single medicine-word image",
        ],
        horizontal=True,
    )
    full_mode = mode.startswith("📄")

    uploaded_file = st.file_uploader(
        "📤 Choose prescription image",
        type=["png", "jpg", "jpeg"],
        help="A clear, well-lit photo. Everything stays on this computer.",
    )

    if uploaded_file:

        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")

        if st.session_state.uploaded_image_name != uploaded_file.name:
            st.session_state.detected = None
            st.session_state.annotated = None
            st.session_state.recognized_result = None

        st.session_state.uploaded_image = image
        st.session_state.uploaded_image_name = uploaded_file.name

        col1, col2 = st.columns([1.15, 1])

        with col1:
            st.subheader("🖼️ Uploaded Prescription")
            st.image(
                st.session_state.annotated or image,
                caption=uploaded_file.name,
                use_container_width=True,
            )

        with col2:

            st.subheader("⚙️ Recognition")

            vision_ok, vision_msg = vision_status_detail()

            if full_mode:
                if not weights_available() and not vision_ok:
                    st.warning(
                        "Neither the medicine detector (`python -m detector.medicine_detector train`) "
                        "nor Vision OCR is ready. Enable Vision (Ollama/Hugging Face) or train the detector, "
                        "or switch to single-word mode."
                    )
                else:
                    st.caption(
                        "Reads every prescribed medicine name, strength, frequency and duration. "
                        "You review every line before anything is saved."
                    )
            else:
                st.caption("Use this for a cropped image of one medicine name.")

            analyze = st.button(
                "🧠 Analyze",
                type="primary",
                use_container_width=True,
                disabled=(full_mode and not weights_available() and not vision_ok),
            )

            if not vision_ok:
                st.info(
                    f"💡 **Vision OCR is disabled** — {vision_msg} "
                    "Without Vision, the CRNN alone may misread medicines outside its small training set.",
                    icon="🤖",
                )

            if analyze:

                has_crnn = os.path.exists(CHECKPOINT_PATH)
                if not has_crnn and not (full_mode and vision_ok):
                    st.error(
                        "CRNN checkpoint not found. "
                        "Make sure crnn_checkpoint.pth is in the project root."
                    )

                else:
                    with st.spinner("Reading handwriting..."):
                        try:
                            model, idx_to_char, device = load_crnn() if has_crnn else (None, None, None)

                            if full_mode:
                                detections = []
                                if weights_available():
                                    try:
                                        detections = load_detector().detect(image)
                                    except Exception:
                                        detections = []

                                # Primary path when Vision is available: read the full
                                # prescription directly so clinic headers aren't treated
                                # as medicines and missed YOLO boxes aren't dropped.
                                vision_results = None
                                if vision_ok:
                                    try:
                                        vision_results = read_full_prescription_with_layout(image)
                                    except Exception:
                                        vision_results = None

                                entries = []
                                if vision_results:
                                    total_v = len(vision_results)
                                    for idx, vr in enumerate(vision_results):
                                        med_name = (vr.get("medicine") or "").strip()
                                        if not med_name:
                                            continue
                                        box, det_conf = _line_box_for_vision(
                                            image, vr.get("y_percent"), detections, idx, total_v
                                        )
                                        crop = image.crop(box)
                                        combined_dose = " ".join(
                                            str(vr[k]).strip()
                                            for k in ("dosage", "frequency", "duration")
                                            if vr.get(k)
                                        )
                                        parsed_fields = parse_prescription_line(combined_dose or med_name)
                                        entries.append(
                                            {
                                                "box": box,
                                                "det_conf": det_conf,
                                                "crop": crop,
                                                "raw_text": med_name,
                                                "crnn_confidence": 0.85,
                                                "match": fuzzy_match_medicine(med_name),
                                                "parsed": parsed_fields,
                                                "vision_data": vr,
                                            }
                                        )
                                else:
                                    # Fallback: YOLO boxes + CRNN (+ single-crop vision if available)
                                    for det in detections:
                                        crop = crop_box(image, det["box"])
                                        if model is not None:
                                            text, conf = recognize_pil(crop, model, idx_to_char, device)
                                        else:
                                            text, conf = "", 0.0

                                        if vision_ok and should_use_fallback(conf):
                                            vision_crop = read_single_crop(crop)
                                            if vision_crop and vision_crop["text"]:
                                                text = vision_crop["text"]
                                                conf = max(conf, vision_crop["confidence"])

                                        parsed_fields = parse_prescription_line(text)
                                        entries.append(
                                            {
                                                "box": det["box"],
                                                "det_conf": det["conf"],
                                                "crop": crop,
                                                "raw_text": text,
                                                "crnn_confidence": conf,
                                                "match": fuzzy_match_medicine(text),
                                                "parsed": parsed_fields,
                                                "vision_data": None,
                                            }
                                        )

                                st.session_state.detected = entries
                                st.session_state.annotated = draw_boxes(image, entries) if entries else None
                                st.session_state.analysis_id = str(random.randint(0, 10**9))
                                st.session_state.prescription = None
                                st.session_state.prescription_source = None
                                if entries:
                                    st.success(f"Found {len(entries)} medicine name(s). Review them below.")
                                else:
                                    st.warning("No medicine names were detected. Try a clearer photo.")
                                st.rerun()

                            else:
                                text, conf = recognize_pil(image, model, idx_to_char, device)

                                # Single-word mode: also try vision fallback
                                # when CRNN confidence is low.
                                if vision_ok and should_use_fallback(conf):
                                    vision_crop = read_single_crop(image)
                                    if vision_crop and vision_crop["text"]:
                                        text = vision_crop["text"]
                                        conf = max(conf, vision_crop["confidence"])

                                match = fuzzy_match_medicine(text)
                                st.session_state.detected = None
                                st.session_state.annotated = None
                                st.session_state.recognized_result = {
                                    "raw_text": text,
                                    "crnn_confidence": conf,
                                    "matched_name": match["matched_name"],
                                    "generic_name": match["generic_name"],
                                    "match_score": match["score"],
                                    "match_confidence": match["confidence"],
                                    "status": match["status"],
                                    "suggestions": match["suggestions"],
                                    "lookalikes": match["lookalikes"],
                                }
                                st.success("Recognition completed.")

                        except Exception as e:
                            st.error(f"Recognition failed: {e}")

    # ---------------- FULL-PRESCRIPTION REVIEW ----------------

    entries = st.session_state.detected

    if full_mode and entries:

        aid = st.session_state.analysis_id

        st.divider()
        st.subheader("📝 Review each medicine")
        st.caption(
            "Nothing is trusted automatically except very close matches. "
            "Pick the right name, or type it yourself - medicines that are "
            "not in the list are welcome."
        )

        for i, entry in enumerate(entries):

            match = entry["match"]
            raw = entry["raw_text"]

            with st.container(border=True):

                c_img, c_form = st.columns([1, 1.6])

                with c_img:
                    st.markdown(f"**#{i + 1}**")
                    st.image(entry["crop"], use_container_width=True)
                    st.caption(
                        f"Read as: **{raw or '(nothing)'}** · "
                        f"reader confidence {entry['crnn_confidence'] * 100:.0f}%"
                    )

                with c_form:
                    st.write(STATUS_LABEL[match["status"]])
                    render_lookalike_warning(match)

                    score_of = {s["name"]: s["score"] for s in match["suggestions"]}
                    options = [s["name"] for s in match["suggestions"]] + [KEEP, MANUAL]
                    # Only auto-pick the top match if BOTH the fuzzy score
                    # confirms it AND the CRNN reader was actually confident.
                    # A low-confidence CRNN reading that happens to match a
                    # known name (e.g. "Kacoal" at 30%) must NOT be trusted.
                    crnn_conf = entry.get("crnn_confidence", 0)
                    if match["status"] == "confirmed" and crnn_conf >= 0.55:
                        default_index = 0
                    else:
                        default_index = options.index(KEEP)   # never pre-pick a guess

                    def _fmt(v, raw=raw, score_of=score_of):
                        if v == KEEP:
                            return f"Keep what was read: {raw or '(nothing)'}"
                        if v == MANUAL:
                            return "Type the name myself..."
                        return f"{v}  ({score_of[v]:.0f}% similar)"

                    choice = st.selectbox(
                        "Medicine name",
                        options,
                        index=default_index,
                        format_func=_fmt,
                        key=f"sel_{aid}_{i}",
                    )

                    if choice == MANUAL:
                        st.text_input("Medicine name", value=raw, key=f"man_{aid}_{i}")

                    # Pre-fill dosage from vision result (exact wording) or parsed data
                    parsed = entry.get("parsed", {})
                    vision_data = entry.get("vision_data") or {}
                    dose_parts = []
                    for field in ("dosage", "frequency", "duration"):
                        val = vision_data.get(field) or parsed.get(field)
                        if val and val != "Not specified" and val not in dose_parts:
                            dose_parts.append(val)
                    prefill_dose = " ".join(dose_parts)

                    st.text_input(
                        "Strength / how often / how long (as written)",
                        value=prefill_dose,
                        placeholder="e.g. 500 mg 1+0+1 5 days",
                        key=f"dose_{aid}_{i}",
                    )
                    st.checkbox("Include in prescription", value=True, key=f"inc_{aid}_{i}")
                    st.checkbox(
                        "Remember this name for next time (if new)",
                        value=True,
                        key=f"add_{aid}_{i}",
                    )

        contribute = st.checkbox(
            "🤝 Help improve the reader: save these word images with my corrected "
            "names on this computer (handwriting only, no patient details)",
            value=False,
        )

        if st.button("✅ Confirm reviewed medicines", type="primary", use_container_width=True):

            medicines = []
            for i, entry in enumerate(entries):

                if not st.session_state.get(f"inc_{aid}_{i}", True):
                    continue

                choice = st.session_state.get(f"sel_{aid}_{i}", KEEP)
                if choice == MANUAL:
                    name = st.session_state.get(f"man_{aid}_{i}", entry["raw_text"])
                elif choice == KEEP:
                    name = entry["raw_text"]
                else:
                    name = choice
                name = (name or "").strip()

                # "Zorbex 250" -> name "Zorbex"; any strength read in the box
                # is used if the user did not type one.
                name = clean_display_name(name) or name
                if not name:
                    continue

                dose_input = st.session_state.get(f"dose_{aid}_{i}", "")
                fields = parse_prescription_line(dose_input)
                read_fields = parse_prescription_line(entry["raw_text"])
                vision_data = entry.get("vision_data") or {}

                dosage_value = fields["dosage"] or read_fields["dosage"]
                if not dosage_value and vision_data.get("dosage") and vision_data["dosage"].lower() in dose_input.lower():
                    dosage_value = vision_data["dosage"]

                freq_value = fields["frequency"]
                if not freq_value and vision_data.get("frequency") and vision_data["frequency"].lower() in dose_input.lower():
                    freq_value = vision_data["frequency"]

                dur_value = fields["duration"]
                if not dur_value and vision_data.get("duration") and vision_data["duration"].lower() in dose_input.lower():
                    dur_value = vision_data["duration"]

                known_before = is_known(name)     # in the list BEFORE this review?
                if not known_before and st.session_state.get(f"add_{aid}_{i}", True):
                    add_user_medicine(name)

                if contribute:
                    save_example(entry["crop"], name, source="app_user")

                medicines.append(
                    {
                        "medicine": name,
                        "generic_name": generic_of(name),
                        "dosage": dosage_value or "Not specified",
                        "frequency": freq_value or "Not specified",
                        "duration": dur_value or "Not specified",
                        "confidence": "high" if known_before else "low",
                    }
                )

            if medicines:
                st.session_state.prescription = {"medicines": medicines}
                st.session_state.prescription_source = "full"
                st.session_state.messages = []
            else:
                st.warning("No medicines were included.")

    if full_mode and st.session_state.prescription_source == "full" and st.session_state.prescription:

        st.divider()
        st.subheader("📋 Reviewed prescription")

        meds = st.session_state.prescription["medicines"]
        st.dataframe(
            pd.DataFrame(meds).rename(
                columns={
                    "medicine": "Medicine",
                    "generic_name": "Generic",
                    "dosage": "Strength",
                    "frequency": "Frequency",
                    "duration": "Duration",
                    "confidence": "Match confidence",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        b1, b2, b3, b4 = st.columns(4)

        if b1.button("💾 Save to history", use_container_width=True):
            for med in meds:
                save_history(
                    st.session_state.uploaded_image_name,
                    med["medicine"],
                    med["dosage"],
                    med["frequency"],
                    med["duration"],
                    "Verified by user",
                )
            st.success("Saved to history.")

        b2.button(
            "Open Patient Guide",
            use_container_width=True,
            on_click=go_to,
            args=(navmod.GUIDE,),
        )
        b3.button(
            "Ask the assistant",
            use_container_width=True,
            on_click=go_to,
            args=(navmod.ASSISTANT,),
        )
        b4.button(
            "Nearest medical shop",
            use_container_width=True,
            on_click=_open_pharmacy_finder,
        )

    # ---------------- SINGLE-WORD RESULT ----------------

    if not full_mode and st.session_state.recognized_result:

        result = st.session_state.recognized_result

        st.divider()
        st.subheader("🧠 Recognition Result")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("CRNN Output", result["raw_text"] or "No text")
        with col2:
            st.metric("CRNN Confidence", f"{result['crnn_confidence'] * 100:.1f}%")
        with col3:
            st.metric("Closest Medicine Similarity", f"{result['match_score']:.1f}%")

        st.write(STATUS_LABEL[result["status"]])
        render_lookalike_warning(result)

        if result["status"] == "confirmed":
            st.markdown(
                f"""
                <div class="medicine-result">
                    <h2>💊 {result['matched_name']}</h2>
                    <p><b>OCR output:</b> {result['raw_text']}</p>
                    <p><b>Generic name:</b> {result['generic_name'] or 'Not available'}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            suggestion_html = "".join(
                f"<li>{s['name']} ({s['score']:.0f}% similar)</li>" for s in result["suggestions"]
            )
            st.markdown(
                f"""
                <div class="warning-result">
                    <h3>⚠️ Verification Required</h3>
                    <p>The system read: <b>{result['raw_text'] or '(nothing)'}</b></p>
                    <p>This name is not confirmed by the medicine list.
                    It may be a medicine that is not in the list yet.</p>
                    {"<p>Possible matches:</p><ul>" + suggestion_html + "</ul>" if suggestion_html else ""}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.info(
            "Unconfirmed OCR output must never be treated as a confirmed medicine "
            "name. Verify the original prescription. Use the Verification page to "
            "correct the name or add it to the medicine list."
        )


# ============================================================
# VERIFICATION (single-word result)
# ============================================================

elif page == navmod.VERIFY:

    page_header("Verification", "Check the extracted medicines against the original before relying on them.", crumbs=["Patients and families", "Verification"])

    result = st.session_state.recognized_result

    if not result:
        st.info(
            "No single-word result is available yet. Use the Prescription "
            "Analyzer (single-word mode). For full prescriptions, review "
            "each medicine directly in the Analyzer."
        )

    else:

        st.subheader("OCR Verification")

        col1, col2 = st.columns(2)

        with col1:
            if st.session_state.uploaded_image:
                st.image(
                    st.session_state.uploaded_image,
                    caption="Original uploaded image",
                    use_container_width=True,
                )

        with col2:

            st.markdown(
                f"""
                <div class="card">
                    <h3>AI Recognition</h3>
                    <p><b>OCR text:</b> {result['raw_text']}</p>
                    <p><b>Status:</b> {STATUS_LABEL[result['status']]}</p>
                    <p><b>CRNN confidence:</b>
                    {result['crnn_confidence'] * 100:.2f}%</p>
                    <p><b>Closest similarity:</b>
                    {result['match_score']:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result["suggestions"] and result["status"] != "confirmed":
                st.caption(
                    "Possible matches: "
                    + ", ".join(f"{s['name']} ({s['score']:.0f}%)" for s in result["suggestions"])
                )

            corrected_name = st.text_input(
                "✏️ Correct medicine name if required",
                value=(
                    result["matched_name"]
                    if result["status"] == "confirmed"
                    else result["raw_text"]
                ),
            )

            dosage = st.text_input("💊 Dosage", placeholder="Example: 500 mg")

            prescription_text = st.text_input(
                "📝 Frequency / Duration text",
                placeholder="Example: BD for 5 days   or   1+0+1 for 5 days",
            )

            parsed = parse_prescription_line(prescription_text)

            st.write("### Extracted Fields")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.write("**Dosage**")
                st.write(parsed["dosage"] or dosage or "Not detected")
            with c2:
                st.write("**Frequency**")
                st.write(parsed["frequency"] or "Not detected")
            with c3:
                st.write("**Duration**")
                st.write(parsed["duration"] or "Not detected")

            add_new = st.checkbox(
                "Remember this name for next time (if new)",
                value=True,
            )
            contribute = st.checkbox(
                "🤝 Save this word image with my corrected name to help improve the reader",
                value=False,
            )

            if st.button("💾 Save Verified Prescription", type="primary"):

                name = clean_display_name(corrected_name) or corrected_name.strip()
                dose_value = parsed["dosage"] or dosage or "Not specified"

                if len(name) < 2:
                    st.warning("Please enter a medicine name.")
                else:
                    known_before = is_known(name)
                    if add_new and not known_before:
                        add_user_medicine(name)

                    if contribute and st.session_state.uploaded_image is not None:
                        save_example(st.session_state.uploaded_image, name, source="app_user")

                    save_history(
                        st.session_state.uploaded_image_name,
                        name,
                        dose_value,
                        parsed["frequency"] or "Not specified",
                        parsed["duration"] or "Not specified",
                        "Verified by user",
                    )

                    # The assistant and Patient Guide now use the CORRECTED values.
                    st.session_state.prescription = {
                        "medicines": [
                            {
                                "medicine": name,
                                "generic_name": generic_of(name),
                                "dosage": dose_value,
                                "frequency": parsed["frequency"] or "Not specified",
                                "duration": parsed["duration"] or "Not specified",
                                "confidence": "high" if known_before else "low",
                            }
                        ]
                    }
                    st.session_state.prescription_source = "single"
                    st.session_state.messages = []

                    st.success("Prescription information saved to history.")


# ============================================================
# MEDICINE DATABASE
# ============================================================

elif page == navmod.MEDICINES:

    page_header("Medicine database", "Search the reference list used to correct and check medicine names.", crumbs=["Reference", "Medicine database"])

    st.write(
        "The medicine list is built from the prescription dataset, any "
        "lists placed in the `lexicon/` folder, and names added by users."
    )

    try:
        db = get_medicine_db()
        stats = lexicon_stats()

        m1, m2 = st.columns([1, 2])
        m1.metric("Medicines in list", len(db))
        m2.dataframe(
            pd.DataFrame({"Source": list(stats.keys()), "Names": list(stats.values())}),
            hide_index=True,
            use_container_width=True,
        )

        if len(stats) <= 1:
            st.info(
                "Only the base dataset is loaded. To cover many more medicines, "
                "put a medicine list (.csv or .xlsx with a brand-name column and "
                "optionally a generic-name column) in the `lexicon/` folder and "
                "restart the app."
            )

        search = st.text_input("🔎 Search medicine", placeholder="Type a medicine name...")

        if search:
            matches = search_lexicon(search)
            if matches:
                st.dataframe(
                    [{"Medicine": n, "Generic Name": g, "Source": s} for n, g, s in matches],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning("No matching medicine found. You can add it below.")

        with st.expander("➕ Add a medicine"):
            new_name = st.text_input("Medicine name", key="new_med_name")
            new_generic = st.text_input("Generic name (optional)", key="new_med_generic")
            if st.button("Add to medicine list"):
                if add_user_medicine(new_name, new_generic):
                    st.success(f"Added {new_name.strip()}.")
                else:
                    st.warning("That name is empty or already in the list.")

    except Exception as e:
        st.error(f"Unable to load medicine database: {e}")


# ============================================================
# HISTORY
# ============================================================

elif page == navmod.HISTORY:

    page_header("Prescription history", "Prescriptions you chose to save in this session.", crumbs=["Reference", "History"])

    history = get_history()

    if not history:
        st.info("No prescriptions have been saved yet.")

    else:

        frame = pd.DataFrame(
            history,
            columns=["Saved at", "Image", "Medicine", "Dosage", "Frequency", "Duration", "Verification"],
        )

        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Download history (CSV)",
            frame.to_csv(index=False).encode("utf-8"),
            file_name="prescription_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        with d2.popover("🗑️ Delete all history", use_container_width=True):
            st.write("This permanently removes every saved entry from this computer.")
            if st.button("Yes, delete everything", type="primary"):
                clear_history()
                st.rerun()

        for row in history:

            (created_at, image_name, medicine, dosage, frequency, duration, confidence) = row

            with st.expander(f"💊 {medicine} — {created_at}"):
                st.write(f"**Image:** {image_name}")
                st.write(f"**Dosage:** {dosage}")
                st.write(f"**Frequency:** {frequency}")
                st.write(f"**Duration:** {duration}")
                st.write(f"**Verification:** {confidence}")


# ============================================================
# PATIENT GUIDE
# ============================================================

elif page == navmod.GUIDE:

    page_header("Patient guide", "A plain-language summary of your prescription.", crumbs=["Patients and families", "Patient guide"])

    prescription = st.session_state.prescription

    if not prescription or not prescription["medicines"]:
        st.info(
            "Analyze and confirm a prescription first. This page then shows "
            "what is written and explains it in simple words."
        )

    else:

        meds = prescription["medicines"]

        st.markdown(
            """
            <div class="safe-note">
            This table only rearranges what is written on the prescription.
            Times marked "Not written" were not on the prescription - ask your
            doctor or pharmacist. Never change or stop a medicine because of
            this page.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        schedule = pd.DataFrame(build_schedule(meds))
        st.dataframe(schedule, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Download this table (CSV)",
            schedule.to_csv(index=False).encode("utf-8"),
            file_name="my_prescription_schedule.csv",
            mime="text/csv",
        )

        unconfirmed = [m["medicine"] for m in meds if m.get("confidence") != "high"]
        if unconfirmed:
            st.warning(
                "These names are not in the medicine list, so they could not be "
                "double-checked: "
                + ", ".join(unconfirmed)
                + ". Check them with your pharmacist."
            )

        st.subheader(f"Simple explanation ({st.session_state.language})")

        if st.button("📖 Explain my prescription", type="primary"):

            system_prompt = build_system_prompt(prescription) + (
                f"\n\nWrite the whole answer in {st.session_state.language}, in very "
                "simple words for someone with no medical background. Keep each "
                "medicine name in English letters exactly as given. Explain only "
                "what is written (medicine, strength, how often, how long). Do not "
                "advise changing, skipping or replacing anything. End by telling "
                "the reader to confirm with their doctor or pharmacist."
            )
            request = [
                {
                    "role": "user",
                    "content": "Please explain this prescription in simple words.",
                }
            ]

            with st.spinner("Preparing explanation..."):
                try:
                    raw_reply = ask_llm(system_prompt, request)
                    reply = validate_response(raw_reply, prescription)
                except Exception as e:
                    reply = f"Sorry, the assistant model is currently unavailable. ({e})"

            st.markdown(reply)
            if st.session_state.language != "English":
                st.caption(
                    "AI translations can contain mistakes, especially for "
                    "medical words. Please confirm with a pharmacist."
                )

    with st.expander("How to read common prescription shorthand"):
        st.table(
            {
                "OD": "Once daily",
                "BD": "Twice daily",
                "TDS": "Three times daily",
                "QID": "Four times daily",
                "HS": "At bedtime",
                "SOS": "Only when needed",
                "STAT": "Immediately",
                "1+0+1": "Morning 1, Afternoon 0, Night 1",
                "1+1+1": "Morning 1, Afternoon 1, Night 1",
            }
        )


# ============================================================
# STUDENT LEARNING
# ============================================================

elif page == navmod.LEARNING:

    page_header("Learning center", "Practise reading prescriptions and learn common abbreviations.", crumbs=["Reference", "Learning center"])

    st.subheader("Common Prescription Abbreviations")

    abbreviations = {
        "OD": "Once daily",
        "BD": "Twice daily",
        "TDS": "Three times daily",
        "QID": "Four times daily",
        "HS": "At bedtime",
        "SOS": "As needed",
        "STAT": "Immediately",
        "1+0+1": "Morning 1 - Afternoon 0 - Night 1 (common in South Asia)",
    }
    st.table(abbreviations)

    st.subheader("🎯 Handwriting Practice")
    st.caption("Can you read what the doctor wrote? Uses the dataset's word images.")

    try:
        from data.load_dataset import load_split

        if "quiz_samples" not in st.session_state:
            st.session_state.quiz_samples = load_split("test")
            st.session_state.quiz_item = random.choice(st.session_state.quiz_samples)
            st.session_state.quiz_round = 0

        path, answer = st.session_state.quiz_item
        st.image(path, width=320)

        guess = st.text_input("Your reading", key=f"quiz_guess_{st.session_state.quiz_round}")

        q1, q2 = st.columns(2)
        if q1.button("Check answer"):
            if guess.strip().lower() == answer.lower():
                st.success(f"Correct - {answer}")
            else:
                st.error(f"It says: {answer}")
                generic = generic_of(answer)
                if generic:
                    st.caption(f"Generic name: {generic}")

        def _next_quiz():
            st.session_state.quiz_item = random.choice(st.session_state.quiz_samples)
            st.session_state.quiz_round += 1

        q2.button("Next word", on_click=_next_quiz)

    except Exception as e:
        st.info(f"Practice mode needs the dataset in the project folder. ({e})")

    st.subheader("How the AI Pipeline Works")

    st.markdown(
        """
        **1. Image Input** - the prescription photo is uploaded.

        **2. Medicine Detection** - a detector (trained on 200 annotated
        prescriptions) finds each medicine name on the page.

        **3. Preprocessing** - each crop is converted and prepared for recognition.

        **4. CRNN + CTC** - a CNN extracts visual features, a Bi-LSTM reads the
        sequence, and CTC decoding turns it into text - so it can read any
        spelling, not only trained names.

        **5. Open Medicine Matching** - the text is compared with a large,
        growing medicine list. Only very close, unambiguous matches are
        accepted automatically; everything else stays as read and is offered
        with suggestions.

        **6. Rule-Based NLP** - strength, frequency (OD/BD/1+0+1) and duration
        are extracted.

        **7. Human Verification** - every result is reviewed before saving.

        **8. AI Assistant** - explains only what is on the prescription.
        """
    )

    st.warning(
        "Educational information only. Prescription interpretation "
        "must be verified by a qualified healthcare professional."
    )


# ============================================================
# AI ASSISTANT
# ============================================================

elif page == navmod.ASSISTANT:

    prescription = st.session_state.prescription

    if prescription is None:
        result = st.session_state.recognized_result
        if result:
            name = result["matched_name"] if result["status"] == "confirmed" else result["raw_text"]
            prescription = {
                "medicines": [
                    {
                        "medicine": name,
                        "generic_name": result["generic_name"],
                        "dosage": "Not specified",
                        "frequency": "Not specified",
                        "duration": "Not specified",
                        "confidence": "high" if result["status"] == "confirmed" else "low",
                    }
                ]
            }
            st.session_state.prescription = prescription
        else:
            prescription = {"medicines": []}

    v_assistant.render(prescription)


elif page == navmod.FIND:
    v_find.render(st.session_state.prescription)

elif page == navmod.MY_CONSULTS:
    v_consults.render()

elif page == navmod.REGISTER:
    v_register.render()

elif page == navmod.PORTAL:
    v_portal.render()

elif page == navmod.ADMIN:
    v_admin.render()


# ============================================================
# ABOUT
# ============================================================

elif page == navmod.ABOUT:

    page_header("About MediScript AI", "Project background, method and limits.", crumbs=["Reference", "About"])

    st.markdown(
        """
        ## AI-Based Prescription Handwriting Recognition and
        Structured Medicine Data Extractor

        Handwritten prescriptions are a known source of misreading and
        medication error. MediScript AI is an academic AI/ML project that
        converts handwritten prescription information into structured,
        verifiable medicine data - and is designed to say "I am not sure"
        instead of guessing.

        ### Technologies

        - Python, PyTorch
        - Object detection (YOLO) for medicine-name localisation
        - CRNN (CNN + Bi-LSTM + CTC) for handwriting recognition
        - RapidFuzz + an open, growing medicine lexicon
        - Rule-based NLP (OD/BD/TDS, 1+0+1, strength, duration)
        - SQLite, Streamlit
        - LLM-based prescription assistant (multilingual)

        ### System Architecture

        ```text
        Prescription Photo
                ↓
        Medicine Detection (YOLO)
                ↓
        Crop + Preprocessing
                ↓
        CNN + Bi-LSTM + CTC
                ↓
        OCR Text
                ↓
        Open-Vocabulary Matching
        (confirmed / ambiguous / suggested / unverified)
                ↓
        Rule-Based NLP
                ↓
        Human Review
                ↓
        Structured Prescription
                ↓
        Patient Guide + AI Assistant
        ```

        ### Design principles

        - Never replace unknown text with a different medicine silently
        - Warn about look-alike names
        - Keep patient images on the user's computer
        - Improve through user-confirmed corrections (opt-in)

        ### Important Limitation

        Handwriting recognition can produce errors. This is an
        educational / decision-support tool, not a prescribing or
        diagnostic system.
        """
    )

    st.info(
        "Always verify extracted medicine names, dosage and frequency "
        "against the original prescription and with a qualified "
        "healthcare professional."
    )


# ============================================================
# FOOTER
# ============================================================

footer()
