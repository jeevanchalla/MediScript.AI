"""
medicine_db.py
--------------
Open-vocabulary medicine lexicon + SAFE tiered fuzzy matching.

Why this replaces the old version
---------------------------------
The old database only contained the ~78 names in the Kaggle word dataset,
so any other medicine was either wrongly "corrected" to one of those 78
or rejected. This version fixes both problems:

1. The lexicon is built from SEVERAL sources, merged automatically:
     a) the Kaggle word-dataset labels (what the CRNN was trained on)
     b) every .csv / .xlsx you drop into the  lexicon/  folder
        (e.g. a Bangladesh or India brand/generic medicine list)
     c) lexicon/user_added.csv  (names users add through the app)

2. Matching never forces a guess. Every result has a STATUS:
     confirmed   - very close to exactly one lexicon name
     ambiguous   - close to two or more DIFFERENT medicines
                   (look-alike / sound-alike risk) -> human must choose
     suggested   - a plausible match exists, but not close enough to trust
     unverified  - nothing similar; the OCR text is kept exactly as read

   Only "confirmed" ever replaces the OCR text automatically. For every
   other status the raw OCR text is preserved and the candidates are shown
   as suggestions, so an unknown medicine is never silently turned into a
   different (possibly dangerous) one.

Run  python -m nlp.medicine_db  to print how many names each source added.
"""

import csv
import os
import re

import pandas as pd
from rapidfuzz import fuzz, process

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEXICON_DIR = os.path.join(PROJECT_ROOT, "lexicon")
USER_FILE = os.path.join(LEXICON_DIR, "user_added.csv")

CONFIRM_THRESHOLD = 90      # >= this (and unambiguous) -> "confirmed"
SUGGEST_THRESHOLD = 65      # >= this -> shown as a suggestion (accommodates 1-2 char handwriting OCR errors)
AMBIGUITY_MARGIN = 4        # two different drugs within this many points -> "ambiguous"
SHORT_NAME_LEN = 4          # very short strings match too easily: require exact

_NAME_HINTS = ("brand", "medicine", "drug", "product", "name")
_NAME_BLOCK = ("generic", "manufactur", "company", "dosage", "strength",
               "form", "type", "category", "class", "effect", "composition",
               "image", "url", "price", "review")
_GENERIC_HINTS = ("generic", "composition", "salt", "active")

_FORM_PREFIX = re.compile(
    r"^(?:(?:tab|tabs|tablet|cap|caps|capsule|syp|syrup|inj|inf|susp|drop|drops|oint|cream)\b\.?|(?:t|c|s)\.\s*|(?:t|c)\s+)\s*",
    re.IGNORECASE,
)
_TRAILING_DOSE = re.compile(
    r"[\s\-]*\(?\d+(?:\.\d+)?\s*(?:mg|mcg|µg|μg|ug|g|ml|iu)\)?\s*$",
    re.IGNORECASE,
)

_state = {}


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def _pick_column(columns, hints, block=()):
    lowered = {c: str(c).lower() for c in columns}
    for hint in hints:
        for col, low in lowered.items():
            if hint in low and not any(b in low for b in block):
                return col
    return None


def _read_table(path):
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")


def _clean(value):
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return "" if text.lower() in ("nan", "none", "null") else text[:120]


def _from_dataset_labels():
    """(name, generic) pairs from the Kaggle word dataset, if it is present."""
    pairs = []
    try:
        from data.load_dataset import load_label_table, _find_column
    except Exception:
        return pairs
    for split in ("train", "val", "test"):
        try:
            df = load_label_table(split)
        except Exception:
            continue
        name_col = _find_column(df, "medicine")
        generic_col = _find_column(df, "generic")
        for _, row in df.iterrows():
            pairs.append((row[name_col], row[generic_col] if generic_col is not None else ""))
    return pairs


def _from_lexicon_folder():
    """{filename: [(name, generic), ...]} for every table in lexicon/."""
    found = {}
    if not os.path.isdir(LEXICON_DIR):
        return found
    for fname in sorted(os.listdir(LEXICON_DIR)):
        if not fname.lower().endswith((".csv", ".xlsx", ".xls")):
            continue
        path = os.path.join(LEXICON_DIR, fname)
        try:
            df = _read_table(path)
        except Exception as exc:
            print(f"[medicine_db] could not read {fname}: {exc}")
            continue
        name_col = _pick_column(df.columns, _NAME_HINTS, _NAME_BLOCK)
        generic_col = _pick_column(df.columns, _GENERIC_HINTS)
        if name_col is None:
            print(f"[medicine_db] {fname}: no medicine/brand-name column found, skipped")
            continue
        found[fname] = [
            (row[name_col], row[generic_col] if generic_col is not None else "")
            for _, row in df.iterrows()
        ]
    return found


def _build():
    entries = {}        # lowercase name -> [display name, generic, source]
    counts = {}

    def add(name, generic, source):
        name = _clean(name)
        if len(name) < 2:
            return
        generic = _clean(generic)
        key = name.lower()
        if key in entries:
            if generic and not entries[key][1]:
                entries[key][1] = generic
            return
        entries[key] = [name, generic, source]
        counts[source] = counts.get(source, 0) + 1

    for name, generic in _from_dataset_labels():
        add(name, generic, "Kaggle word dataset")
    for fname, pairs in _from_lexicon_folder().items():
        for name, generic in pairs:
            add(name, generic, fname)

    _state["entries"] = entries
    _state["keys"] = list(entries.keys())
    _state["counts"] = counts


def _ensure():
    if "entries" not in _state:
        _build()


def reload_lexicon():
    """Force a rebuild (e.g. after dropping a new CSV into lexicon/)."""
    _state.clear()
    _build()


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def get_medicine_db() -> dict:
    """{medicine_name: generic_name_or_None} - same shape the app already uses."""
    _ensure()
    return {v[0]: (v[1] or None) for v in _state["entries"].values()}


def lexicon_stats() -> dict:
    """{source: number_of_names_it_contributed}"""
    _ensure()
    return dict(_state["counts"])


def normalize_query(text: str) -> str:
    """Strip 'Tab.' prefixes and trailing strengths ('500 mg') from OCR text."""
    t = (text or "").strip()
    t = _FORM_PREFIX.sub("", t)
    t = _TRAILING_DOSE.sub("", t)
    t = re.sub(r"[^A-Za-z0-9\s\-]", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def clean_display_name(text: str) -> str:
    """Like normalize_query but keeps the original capitalisation (for adding new names)."""
    t = (text or "").strip()
    t = _FORM_PREFIX.sub("", t)
    if "/" not in t:
        t = _TRAILING_DOSE.sub("", t)
    t = re.sub(r"[^A-Za-z0-9\s\-/]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def is_known(name: str) -> bool:
    _ensure()
    return (name or "").strip().lower() in _state["entries"]


def generic_of(name: str):
    _ensure()
    entry = _state["entries"].get((name or "").strip().lower())
    return (entry[1] or None) if entry else None


def add_user_medicine(name: str, generic: str = "") -> bool:
    """Add a medicine to the lexicon permanently. Returns False if it already exists."""
    _ensure()
    name = _clean(name)
    if len(name) < 2 or name.lower() in _state["entries"]:
        return False
    generic = _clean(generic)

    os.makedirs(LEXICON_DIR, exist_ok=True)
    new_file = not os.path.exists(USER_FILE)
    with open(USER_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["medicine_name", "generic_name"])
        writer.writerow([name, generic])

    _state["entries"][name.lower()] = [name, generic, "user_added.csv"]
    _state["keys"].append(name.lower())
    _state["counts"]["user_added.csv"] = _state["counts"].get("user_added.csv", 0) + 1
    return True


def search_lexicon(text: str, limit: int = 25):
    """Substring matches first, then fuzzy matches. Returns [(name, generic, source)]."""
    _ensure()
    q = (text or "").strip().lower()
    if not q:
        return []
    keys = _state["keys"]
    hits = [k for k in keys if q in k]
    if len(hits) < limit:
        for key, score, _ in process.extract(q, keys, scorer=fuzz.ratio, limit=limit):
            if score >= SUGGEST_THRESHOLD and key not in hits:
                hits.append(key)
    out = []
    for k in hits[:limit]:
        display, generic, source = _state["entries"][k]
        out.append((display, generic or "Not available", source))
    return out


def fuzzy_match_medicine(raw_text: str, top_k: int = 3) -> dict:
    """
    Returns:
        {
          "matched_name": str|None,   # lexicon name ONLY when status == "confirmed"
          "generic_name": str|None,
          "score": float,             # best similarity, 0-100
          "confidence": "high"|"low", # kept for backward compatibility
          "status": "confirmed"|"ambiguous"|"suggested"|"unverified",
          "ambiguous": bool,
          "lookalikes": [...],        # OTHER, different medicines that are also very similar
          "suggestions": [{"name", "generic", "score"}, ...],
        }
    """
    _ensure()
    result = {
        "matched_name": raw_text or None,
        "generic_name": None,
        "score": 0.0,
        "confidence": "low",
        "status": "unverified",
        "ambiguous": False,
        "lookalikes": [],
        "suggestions": [],
    }

    query = normalize_query(raw_text)
    keys = _state["keys"]
    if not query or not keys:
        return result

    candidates_ratio = process.extract(query, keys, scorer=fuzz.ratio, limit=top_k + 3)
    candidates_token = process.extract(query, keys, scorer=fuzz.token_set_ratio, limit=top_k + 3)
    # Merge: keep the higher score for each key
    best_scores = {}
    for key, score, idx in candidates_ratio + candidates_token:
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
    candidates = sorted(best_scores.items(), key=lambda x: x[1], reverse=True)[: top_k + 3]
    candidates = [(k, s, 0) for k, s in candidates]
    suggestions = []
    for key, score, _ in candidates:
        if score < SUGGEST_THRESHOLD:
            break
        display, generic, _src = _state["entries"][key]
        suggestions.append({"name": display, "generic": generic or None, "score": round(float(score), 1)})
    suggestions = suggestions[:top_k]

    best_score = float(candidates[0][1])
    result["score"] = best_score
    result["suggestions"] = suggestions
    if not suggestions:
        return result

    best = suggestions[0]
    close_rivals = [
        s for s in suggestions[1:]
        if best["score"] - s["score"] <= AMBIGUITY_MARGIN
        and (s["generic"] or "").lower() != (best["generic"] or "").lower()
    ]

    result["lookalikes"] = [
        s for s in suggestions[1:]
        if s["score"] >= 85 and (s["generic"] or "").lower() != (best["generic"] or "").lower()
    ]

    too_short = len(query) <= SHORT_NAME_LEN and best_score < 100

    is_exact = best["name"].strip().lower() == query.strip().lower()

    if best_score >= CONFIRM_THRESHOLD and not too_short:
        if close_rivals and not is_exact:
            result["status"] = "ambiguous"
            result["ambiguous"] = True
            result["matched_name"] = best["name"]
            result["generic_name"] = best["generic"]
        else:
            result.update(
                matched_name=best["name"],
                generic_name=best["generic"],
                confidence="high",
                status="confirmed",
            )
    else:
        result["status"] = "suggested"

    return result


if __name__ == "__main__":
    _ensure()
    print(f"Total medicine names in lexicon: {len(_state['entries'])}")
    for source, n in lexicon_stats().items():
        print(f"  {source}: {n}")
