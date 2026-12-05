# MediScript AI — Prescription Handwriting Recognition & Information Assistant (v2)

Reads medicine names from a photo of a handwritten prescription, extracts dose /
frequency / duration, and lets the user ask questions about the result in a
Streamlit app.

> **Not medical advice.** The system *suggests and flags*; a human (the patient,
> a pharmacist or the doctor) must confirm every medicine. It never diagnoses,
> prescribes, or changes a dose.

## How it works

```
Full prescription photo
  → YOLOv8 detector            finds each medicine-name box        (detector/)
  → crop + preprocess          grayscale, 32×128, normalise        (preprocessing/)
  → CRNN (CNN + BiLSTM + CTC)  raw text + confidence               (model/)
  → vision-LLM fallback        only if CRNN confidence < 0.55      (chatbot/vision_ocr.py)
  → fuzzy match vs. lexicon    confirmed / ambiguous / suggested / unverified   (nlp/medicine_db.py)
  → rule-based NLP             dose, BD/TDS/1+0+1, duration        (nlp/rule_based_nlp.py)
  → structured dict → Streamlit pages + chatbot (prompt → LLM → validator)     (app.py, chatbot/)
```

**Matching tiers.** Only a `confirmed` match (similarity ≥ 90 and not close to a
different drug) replaces what the CRNN read. `ambiguous` (two different drugs
within 4 points) and `suggested` (≥ 65) are shown as suggestions; `unverified`
keeps the OCR text exactly as read. Medicines missing from the lexicon are
therefore never silently "corrected" into the wrong drug.

**Two safety layers on the chatbot.** The system prompt restricts the LLM to the
extracted data (`prompt_builder.py`); afterwards `validator.py` overrides the
reply if it names a low-confidence medicine without a caveat, and appends a
safety footer.

## Project structure

```
major1/
├── app.py                      Streamlit UI (9 pages)
├── pipeline.py                 CRNN → fuzzy match → NLP, as a script
├── requirements.txt
├── .env.example                copy to .env and add your HF_TOKEN
├── .gitignore
├── crnn_checkpoint.pth         trained CRNN
├── yolov8n.pt                  base YOLO weights
│
├── preprocessing/              image_preprocessing.py
├── detector/                   medicine_detector.py, medicine_box.pt (trained)
├── model/                      crnn_model.py, train.py, inference.py
├── nlp/                        medicine_db.py, rule_based_nlp.py, schedule.py
├── chatbot/                    prompt_builder.py, llm_client.py, validator.py, vision_ocr.py
├── data/                       load_dataset.py, extra_data.py, synthetic.py
├── tools/                      label_crops.py (Streamlit labelling tool)
├── lexicon/                    indian_medicines.csv (~2,500 names), user_added.csv
├── sample_data/                sample_prescription.json
├── docs/                       VIVA_NOTES.md
│
├── Dataset/                    200 full prescription photos + YOLO boxes (1,086 boxes)
├── Doctors Handwritten Prescription BD dataset/
│                               Kaggle word crops: 4,680 images, 78 classes
│                               (Training 3,120 / Validation 780 / Testing 780)
├── data_extra/                 your own labelled crops (crops/) and synthetic words (synthetic/)
└── detector_data/runs/         YOLO training outputs: curves, confusion matrix, results.csv
```

`detector_data/yolo/` (the train/val copy of the images) is **not** shipped; it is
rebuilt in one command (step 3 below). `prescription_history.db` is created by
the app on first run.

App pages: Home · Prescription Analyzer · Verification · Medicine Database ·
Prescription History · Patient Guide · Student Learning · AI Assistant · About.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env
# edit .env and paste your own Hugging Face token (a "Read" token is enough)
streamlit run app.py
```

The trained weights are included, so the app runs without retraining. The
detector and CRNN work without a token; the **vision fallback and the AI
Assistant need `HF_TOKEN`**.

## Retraining (optional)

Run from the project root with the virtual environment active.

1. **Lexicon** — drop any extra medicine list (.csv/.xlsx) into `lexicon/`
   (see `lexicon/README.txt`; never use datasets with synthetic/made-up names),
   then check it: `python -m nlp.medicine_db`
2. **Word-crop dataset** — already in place. To re-download it:
   `kaggle datasets download -d mamun1113/doctors-handwritten-prescription-bd-dataset`
   and unzip anywhere inside the project (or set `DATASET_DIR`).
   `data/load_dataset.py` finds the files by itself.
3. **Detector**
   ```bash
   python -m detector.medicine_detector prepare      # rebuilds detector_data/yolo (160 train / 40 val)
   python -m detector.medicine_detector train        # 60 epochs → detector/medicine_box.pt
   python -m detector.medicine_detector test path/to/photo.jpg
   ```
4. **Label more real crops** (model-assisted once a checkpoint exists):
   `streamlit run tools/label_crops.py` → writes `data_extra/labels.csv`
5. **Synthetic words** (optional; add handwriting `.ttf` fonts to a `fonts/` folder):
   `python -m data.synthetic --max-names 1500 --per-name 3`
6. **CRNN**: `python -m model.train` — 15 epochs, batch 32, Adam (lr 1e-3), CTC loss,
   trained on the original split + your labelled crops + up to 4,000 synthetic images.
   Single-image check: `python -m model.inference crnn_checkpoint.pth path/to/crop.png`
7. **Whole chain on one crop**: `python pipeline.py path/to/crop.png`

## Results so far (be honest in the viva)

Detector (YOLOv8n, 60 epochs, 640 px, batch 8; held-out **40 images**, final epoch,
from `detector_data/runs/medicine_box/results.csv`):

| Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|
| 0.83 | 0.73 | 0.83 | 0.44 |

- 40 validation images is a small sample — treat these numbers as indicative.
  `prepare` shuffles with a fixed seed, but the exact split can differ across
  machines, so retraining may give slightly different figures.
- No CRNN accuracy figure is recorded in this project. Evaluate it on the
  original **test** split *and* on a held-out slice of newly labelled real crops;
  the second number is the realistic one. Synthetic data widens vocabulary, not
  real-handwriting accuracy.

## Privacy and security

- **Never commit `.env`** — it holds your token (`.gitignore` already excludes it).
  If a token has ever been shared in a zip, repo or chat, revoke it at
  <https://huggingface.co/settings/tokens> and create a new one.
- Images are processed in memory and are only saved if the user ticks the
  opt-in "contribute" box. **When the vision fallback or AI Assistant is used,
  the relevant crop / full image / extracted data is sent to Hugging Face's
  inference providers** (models: `google/gemma-3-4b-it` → `gemma-3-12b-it` for
  vision, `Qwen/Qwen2.5-7B-Instruct` for chat). Leave `HF_TOKEN` unset to keep
  everything local.
- `prescription_history.db` stores extracted prescription details; it is
  git-ignored, and the app has a delete-history button.

## What is yours vs. external

**Your work:** preprocessing, CRNN + CTC decoding, YOLO detector training, lexicon
and 4-tier fuzzy matching, rule-based NLP, schedule table, validator, UI,
labelling tool, synthetic-data generator.

**External components:** pretrained YOLOv8n starting weights (Ultralytics), the
Kaggle word-crop dataset, and the Hugging Face–hosted LLMs used only for
conversation and the low-confidence vision fallback.


## Professional network and AI agent (new)

* **Register as a Professional** - intern doctors, senior doctors and chemists apply; an administrator verifies
  the registration number before anyone is listed (`ADMIN_PASSCODE` in `.env`).
* **AI Assistant (semi-agent)** - answers from the prescription; when a question needs a person it proposes
  ranked, verified professionals. The patient reviews and consents before anything is sent.
* **Find a Professional / My Consultations / Professional Portal / Admin Console** - the full request, reply
  and verification flow. Data is stored in `mediscript_network.db` (git-ignored).
* Demo data: Admin Console > "Demo data and housekeeping" > *Load demo professionals* (clearly marked, remove before real use).
* Design system and safety rules: `docs/DESIGN_GUIDELINES.md`. Tests: `python -m pytest tests -q`.
