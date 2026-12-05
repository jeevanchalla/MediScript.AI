"""
label_crops.py
--------------
Turns the 1,086 medicine boxes in Dataset.zip into NEW training words.

The boxes have no text labels - this small tool shows one cropped box at a
time and lets you type the medicine name. If you already trained the CRNN,
its guess is pre-filled, so most of the time you only press Enter.

Run from the project root:
    streamlit run tools/label_crops.py

Labels go to data_extra/labels.csv and are used automatically by
python -m model.train  (see USE_EXTRA_REAL in model/train.py).
"""

import os
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from data.extra_data import labelled_ids, save_example
from detector.medicine_detector import iter_ground_truth_crops
from nlp.medicine_db import fuzzy_match_medicine, is_known, add_user_medicine, clean_display_name

CHECKPOINT_PATH = "crnn_checkpoint.pth"

st.set_page_config(page_title="Label medicine crops", page_icon="🏷️")
st.title("🏷️ Label medicine crops")
st.caption("Type the text inside the box exactly as written (e.g. \"Zimax (500mg)\"). "
           "Skip anything unreadable - a wrong label hurts more than a missing one.")

dataset_dir = st.sidebar.text_input("Dataset folder (contains images/ and labels/)", value="")


@st.cache_data(show_spinner="Cutting out medicine boxes...")
def all_crops(folder):
    return [(f"{stem}_{i}", crop) for stem, i, crop in iter_ground_truth_crops(folder or None)]


@st.cache_resource
def model_bundle():
    if not os.path.exists(CHECKPOINT_PATH):
        return None
    from model.inference import load_model
    return load_model(CHECKPOINT_PATH)


def guess(crop):
    bundle = model_bundle()
    if bundle is None:
        return ""
    from model.inference import recognize_word
    model, idx_to_char, device = bundle
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        crop.save(path)
        return recognize_word(path, model, idx_to_char, device)["text"]
    finally:
        os.remove(path)


try:
    crops = all_crops(dataset_dir)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

done = labelled_ids()
todo = [(cid, crop) for cid, crop in crops if f"extra_{__import__('hashlib').md5(crop.convert('RGB').tobytes()).hexdigest()[:12]}.png" not in done]

st.progress(1 - len(todo) / max(1, len(crops)), text=f"{len(crops) - len(todo)} / {len(crops)} labelled")

if not todo:
    st.success("All crops are labelled. Now run:  python -m model.train")
    st.stop()

if "pos" not in st.session_state:
    st.session_state.pos = 0
pos = min(st.session_state.pos, len(todo) - 1)
crop_id, crop = todo[pos]

st.image(crop, caption=f"Crop {crop_id}", use_container_width=True)

prefill = guess(crop)
if prefill:
    match = fuzzy_match_medicine(prefill)
    st.caption(f"Model guess: {prefill}")

name = st.text_input("Medicine name", value=prefill, key=f"name_{crop_id}")
add_to_lexicon = st.checkbox("Also add this name to the medicine list if it is new", value=True)

c1, c2 = st.columns(2)
if c1.button("💾 Save & next", type="primary", use_container_width=True):
    if len(name.strip()) < 2:
        st.warning("Type a name, or press Skip.")
    else:
        save_example(crop, name, source="dataset_crop")
        clean = clean_display_name(name)          # "Zimax (500mg)" -> "Zimax"
        if add_to_lexicon and clean and not is_known(clean):
            add_user_medicine(clean)
        st.rerun()
if c2.button("⏭️ Skip (unreadable)", use_container_width=True):
    st.session_state.pos = pos + 1
    st.rerun()
