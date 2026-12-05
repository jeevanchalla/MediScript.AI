# Viva Notes

## What each file does, in plain language

- **`preprocessing/image_preprocessing.py`** — Turns a word-crop image into a
  fixed-size, normalized tensor (grayscale, resized to a fixed height, padded
  to a fixed width) so every image fed to the CRNN has the same shape.
- **`model/crnn_model.py`** — The CRNN itself: convolutional layers extract
  visual features and collapse the image height down to 1, leaving width as
  a sequence of "time steps"; a bidirectional LSTM reads that sequence in
  both directions to understand character order; a final linear layer scores
  every possible character at each time step.
- **`model/train.py`** — Builds a character vocabulary from the training
  labels, then trains the CRNN with CTC loss, which lets the model learn to
  output a text sequence without needing exact per-character bounding boxes.
- **`model/inference.py`** — Loads a trained checkpoint and greedily decodes
  its output into text (collapsing repeated characters, removing blanks),
  plus a confidence score from how sure the model was at each step.
- **`nlp/medicine_db.py`** — Builds the medicine name/generic name database
  directly from the dataset's own label files, then fuzzy-matches the CRNN's
  raw output against it to correct small misreadings.
- **`nlp/rule_based_nlp.py`** — Regex rules that pull dosage, frequency, and
  duration out of recognized text, expanding standard abbreviations (BD, OD,
  TDS, HS, SOS, STAT).
- **`pipeline.py`** — Runs a word image through all of the above in order and
  assembles the final structured dictionary, including a combined confidence
  flag.
- **`chatbot/`** — Turns that structured dictionary into a system prompt,
  sends it plus the conversation to a Hugging Face model, and validates the
  reply before showing it.

## Expected questions and answers

**Why CTC loss instead of just classifying each image into one of the 78
medicine classes?**
CTC lets the model learn to read arbitrary character sequences instead of
being locked to the exact 78 training labels. That's what makes the fuzzy
matching stage meaningful — the CRNN can output something close-but-not-exact
(e.g. a misspelled brand it's never seen written that way), and matching
against the medicine database corrects it. A pure classifier would have no
way to represent "close but not quite."

**How does CTC actually work, simply?**
The model outputs a probability distribution over characters (plus a
"blank" symbol) at every time step across the image's width. CTC loss
sums over every possible alignment of the target text within those time
steps, so the model doesn't need to be told exactly which pixels correspond
to which character — it learns that alignment itself.

**Why fuzzy matching after the CRNN instead of trusting its raw output?**
Handwriting recognition is never perfect, especially on messy handwriting.
Fuzzy matching (character-similarity scoring) catches near-misses like
"Pracetamol" and maps them to the real medicine name if they're close enough
— and importantly, refuses to guess when nothing is close enough, which is
what "low confidence" means downstream.

**Where does the dosage/frequency/duration extraction happen, and why
rule-based instead of another model?**
`rule_based_nlp.py` — plain regex and an abbreviation dictionary. A rule-based
approach is transparent, doesn't need training data of its own, and is
completely explainable in a viva: "BD matches this regex/dictionary entry" is
a much stronger answer than "the model decided."

**Why did you use Hugging Face for the chatbot?**
It gives free access to open-source instruction-tuned chat and vision models
through one simple API (`InferenceClient`), so there's no need to train, host,
or pay for an LLM — appropriate for a student project. The LLM holds the
conversation and acts as a low-confidence fallback reader; it is not the main
extraction path.

**How do you prevent the chatbot from hallucinating?**
Two layers: the system prompt restricts it to only the extracted data, and
`chatbot/validator.py` re-checks the reply afterward and overrides it if the
model treats a low-confidence medicine as certain.

**What happens when CRNN confidence or fuzzy-match confidence is low?**
`pipeline.py` marks that entry `"confidence": "low"`. The chatbot is
instructed to say the name couldn't be confidently recognized and to
recommend verifying with a pharmacist — it never guesses.

**Is the chatbot replacing a doctor?**
No — it only explains what the pipeline already extracted. It's explicitly
told never to diagnose, prescribe, change a dose, or suggest alternatives.

**What is the role of the LLM in this project?**
Two roles, both through Hugging Face. (1) The chatbot: turning the structured
dictionary and a user's question into a conversational answer. (2) A *fallback
reader*: if the CRNN's confidence on a crop is below 0.55, a vision model
(`gemma-3-4b-it`, then `gemma-3-12b-it`) re-reads that crop. So in v2 the LLM
can influence recognition, but only as a fallback; the primary reading, the
lexicon matching and the dose/frequency/duration extraction are our own code,
and the result still goes through the same matching tiers and human
confirmation.

---

# v2 additions

## Extra files

- **`detector/medicine_detector.py`** — YOLOv8n that finds every medicine-name
  box on a *full* prescription photo (one class, "medicine"), so the CRNN no
  longer needs hand-cropped words. `prepare` builds the train/val split,
  `train` trains it, `MedicineDetector.detect()` is used by the app.
- **`chatbot/vision_ocr.py`** — fallback reader for low-confidence crops.
- **`nlp/schedule.py`** — shows what the prescription *says* (e.g. 1+0+1 →
  morning/night) without inventing timings that are not written.
- **`data/extra_data.py`, `data/synthetic.py`, `tools/label_crops.py`** — more
  training vocabulary: real crops you label, plus synthetic font-rendered words.
- **`lexicon/`** — ~2,500 Indian medicine names merged with the dataset's 78.

## More expected questions

**Why add a detector? What does it train on?**
The CRNN only reads one pre-cropped word. Real users upload a whole page, so a
detector must first locate the medicine names. It trains on `Dataset/`: 200
photos with 1,086 YOLO boxes (160 train / 40 validation).

**What are the detector's numbers, and how far can you trust them?**
Final epoch on the 40 held-out images: precision 0.83, recall 0.73, mAP@50 0.83,
mAP@50-95 0.44 (60 epochs, 640 px, batch 8). Good at *finding* names, weaker at
tight box placement (mAP@50-95), and 40 images is a small validation set, so
these are indicative, not definitive.

**Why four matching tiers instead of "match or no match"?**
Wrongly "correcting" an unknown drug into a similar-looking one is dangerous
(e.g. look-alike names). Only `confirmed` (score ≥ 90, no different drug within
4 points) replaces the OCR text. `ambiguous` and `suggested` are offered to the
user; `unverified` keeps the raw reading. The system refuses to guess.

**What is the honest limit of the CRNN?**
It was trained on a 78-class dataset plus a few real crops and synthetic words.
Synthetic fonts add vocabulary, not real handwriting variety, so accuracy on
unseen real handwriting should be measured on a held-out set of newly labelled
real crops, not just the original test split. No CRNN accuracy number is stored
in the project; run the evaluation before the viva and quote that.

**What happens to the user's data?**
Images are processed in memory and stored only if the user opts in. History is
in a local SQLite file the user can delete. If an `HF_TOKEN` is set, low-confidence
crops and chatbot context are sent to Hugging Face; without a token, nothing
leaves the machine.
