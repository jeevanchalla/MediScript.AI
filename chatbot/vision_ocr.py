"""
vision_ocr.py
-------------
Uses a multimodal LLM (local Ollama vision model by default, or Hugging Face
when LLM_PROVIDER=huggingface) to read handwritten prescriptions when the CRNN
confidence is too low.

This acts as a FALLBACK: the CRNN pipeline runs first. If confidence is
below a threshold, this module re-reads the crop (or full image) using a
vision-capable LLM and returns structured text.
"""

import base64
import io
import json
import os
import re

import requests
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from PIL import Image

from chatbot.llm_client import ollama_connect_url

load_dotenv()

_CONFIDENCE_THRESHOLD = 0.55  # below this, use the vision fallback
_DEFAULT_PROVIDER = "ollama"
_DEFAULT_OLLAMA_URL = "http://localhost:11434"
_DEFAULT_OLLAMA_VISION_MODEL = "gemma3:4b"
_VISION_MODEL_HINTS = (
    "gemma3:4b",
    "gemma3:12b",
    "gemma3:27b",
    "llama3.2-vision",
    "qwen2.5vl",
    "qwen3-vl",
    "minicpm-v",
    "llava",
    "bakllava",
    "moondream",
    "vision",
    "-vl",
)


def _provider() -> str:
    return os.environ.get("LLM_PROVIDER", _DEFAULT_PROVIDER).strip().lower()


def _ollama_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", _DEFAULT_OLLAMA_URL).rstrip("/")


def _ollama_connect_url() -> str:
    return ollama_connect_url(_ollama_url())


def _ollama_vision_model() -> str:
    return os.environ.get(
        "OLLAMA_VISION_MODEL",
        os.environ.get("OLLAMA_MODEL", _DEFAULT_OLLAMA_VISION_MODEL),
    )


def _is_vision_model_name(name: str) -> bool:
    low = (name or "").strip().lower()
    if not low or low.startswith("gemma3:1b"):
        return False
    return any(hint in low for hint in _VISION_MODEL_HINTS) or (
        low.startswith("gemma3") and ":1b" not in low
    )


def _installed_ollama_models() -> list[str] | None:
    try:
        resp = requests.get(f"{_ollama_connect_url()}/api/tags", timeout=2.5)
        if not resp.ok:
            return None
        models = resp.json().get("models") or []
        return [m.get("name", "") for m in models if isinstance(m, dict) and m.get("name")]
    except Exception:
        return None


def _pick_ollama_vision_model(installed: list[str]) -> str | None:
    preferred = _ollama_vision_model()
    if preferred in installed:
        return preferred
    pref_base = preferred.split(":")[0]
    for name in installed:
        if name.split(":")[0] == pref_base and _is_vision_model_name(name):
            return name
    for name in installed:
        if _is_vision_model_name(name):
            return name
    return None


def vision_status_detail() -> tuple[bool, str]:
    """Return (available, human_readable_status) for UI diagnostics."""
    if _provider() == "huggingface":
        if bool(os.environ.get("HF_TOKEN", "").strip()):
            return True, "Hugging Face vision inference is configured."
        return False, "HF_TOKEN is not set in .env for Hugging Face vision."

    installed = _installed_ollama_models()
    if installed is None:
        return False, (
            f"Ollama is not reachable at {_ollama_url()}. "
            "Start Ollama and pull a vision model (e.g. `ollama pull gemma3:4b`)."
        )
    picked = _pick_ollama_vision_model(installed)
    if picked:
        return True, f"Ollama vision ready ({picked})."
    return False, (
        "Ollama is running, but no vision model was found. "
        f"Run `ollama pull {_ollama_vision_model()}` for accurate prescription reading."
    )


def is_vision_available() -> bool:
    """Return True if a vision fallback backend is configured and reachable."""
    if _provider() == "huggingface":
        return bool(os.environ.get("HF_TOKEN", "").strip())
    installed = _installed_ollama_models()
    if installed is None:
        return False
    if not installed:
        return False
    return _pick_ollama_vision_model(installed) is not None


def _get_hf_client():
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return None
    return InferenceClient(api_key=token, provider="auto")


def _image_to_b64(pil_image: Image.Image, max_size: int = 512, quality: int = 88) -> str:
    """Convert PIL image to base64 JPEG string."""
    img = pil_image.convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _ask_vision(pil_image: Image.Image, prompt: str, max_size: int, max_tokens: int) -> str | None:
    b64 = _image_to_b64(pil_image, max_size=max_size)

    if _provider() == "huggingface":
        client = _get_hf_client()
        if client is None:
            return None
        data_url = f"data:image/jpeg;base64,{b64}"
        env_model = os.environ.get("HF_VISION_MODEL", "").strip()
        candidates = [env_model] if env_model else []
        for m in ("google/gemma-3-12b-it", "google/gemma-3-4b-it", "Qwen/Qwen2.5-VL-7B-Instruct"):
            if m not in candidates:
                candidates.append(m)
        for model_name in candidates:
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_url}},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                    max_tokens=max_tokens,
                    temperature=0.1,
                )
                return response.choices[0].message.content.strip()
            except Exception as exc:
                print(f"[vision_ocr] HF vision ({model_name}) failed: {exc}")
        return None

    model_name = _ollama_vision_model()
    installed = _installed_ollama_models()
    if installed:
        picked = _pick_ollama_vision_model(installed)
        if picked:
            model_name = picked

    try:
        resp = requests.post(
            f"{_ollama_connect_url()}/api/chat",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": max_tokens},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return ((resp.json().get("message") or {}).get("content") or "").strip()
    except Exception as exc:
        print(f"[vision_ocr] Ollama vision ({model_name}) failed: {exc}")
        return None


def read_single_crop(pil_image: Image.Image) -> dict | None:
    """
    Read a single medicine-name crop using the vision LLM.

    Returns:
        {"text": str, "confidence": float} or None on failure
    """
    prompt = (
        "This is a cropped image of a handwritten medicine name from a doctor's "
        "prescription. Read EXACTLY what is written. Return ONLY the medicine "
        "name - nothing else. If you also see dosage (like 500mg), include it "
        "after the name separated by a space. Do not add explanations."
    )
    raw = _ask_vision(pil_image, prompt, max_size=512, max_tokens=60)
    if not raw:
        return None
    text = re.sub(r'^["\']|["\']$', "", raw)
    text = text.split("\n")[0].strip().rstrip(".")
    if text:
        return {"text": text, "confidence": 0.85}
    return None


def _extract_json_list(raw: str) -> list | None:
    """Parse a JSON list of medicine dicts robustly from model output."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    candidates = []
    for fenced in re.findall(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE):
        candidates.append(fenced.strip())
    candidates.append(cleaned)

    decoder = json.JSONDecoder()
    for text in candidates:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict) and isinstance(parsed.get("medicines"), list):
                return parsed["medicines"]
        except Exception:
            pass
        for idx, ch in enumerate(text):
            if ch in "[{":
                try:
                    parsed, _ = decoder.raw_decode(text[idx:])
                    if isinstance(parsed, list):
                        return parsed
                    if isinstance(parsed, dict) and isinstance(parsed.get("medicines"), list):
                        return parsed["medicines"]
                except Exception:
                    continue
    return None


def _read_full_prescription_internal(pil_image: Image.Image, include_layout: bool) -> list | None:
    layout_field = ', "y_percent": 32' if include_layout else ""
    layout_rule = (
        "- y_percent: integer 0-100 estimating how far down the page that medicine line appears\n"
        if include_layout
        else ""
    )
    prompt = (
        "You are reading a doctor's handwritten prescription image. Extract ONLY the "
        "prescribed medicines in top-to-bottom order.\n\n"
        "IMPORTANT — DO NOT include clinic/hospital names or logos, doctor names, "
        "qualifications, patient names, dates, addresses, phone numbers, or signatures.\n\n"
        "Return ONLY a JSON array like this:\n"
        f'[{{"medicine": "T. Cabugolin", "dosage": "0.25 mg", "frequency": "twice weekly", "duration": "4 weeks"{layout_field}}}]\n\n'
        "Rules:\n"
        "- Read exactly what is written; do not guess or substitute a different medicine\n"
        "- If alternative brands are separated by '/' on the same prescription item (e.g. 'Dailyshine 60k / Methycal 60k / Devira 60k'), keep them together in 'medicine'\n"
        "- Include strength/dosage (e.g. 0.25 mg, 60k, 50 mcg) in 'dosage' if written, else null\n"
        "- Include timing/instruction (e.g. OD, BD, twice weekly, weekly once, 1-0-0, empty stomach) in 'frequency' if written, else null\n"
        "- Include duration (e.g. 4 weeks, 8 weeks, 5 days) in 'duration' if written, else null\n"
        f"{layout_rule}"
        "- Return ONLY the JSON array, no other text"
    )
    raw = _ask_vision(pil_image, prompt, max_size=1536, max_tokens=800)
    if not raw:
        return None
    try:
        medicines = _extract_json_list(raw)
        if not medicines:
            return None
        result = []
        for med in medicines:
            if not isinstance(med, dict) or not med.get("medicine"):
                continue
            item = {
                "medicine": str(med.get("medicine", "")).strip(),
                "dosage": str(med.get("dosage") or "").strip() or None,
                "frequency": str(med.get("frequency") or "").strip() or None,
                "duration": str(med.get("duration") or "").strip() or None,
            }
            if include_layout:
                y_val = med.get("y_percent")
                try:
                    y_num = float(y_val) if y_val is not None else None
                    item["y_percent"] = max(0.0, min(100.0, y_num)) if y_num is not None else None
                except (TypeError, ValueError):
                    item["y_percent"] = None
            result.append(item)
        if result:
            return result
    except Exception as exc:
        print(f"[vision_ocr] read_full_prescription parse failed: {exc}")
    return None


def read_full_prescription(pil_image: Image.Image) -> list | None:
    """
    Read ALL medicines from a full prescription photo using the vision LLM.

    Returns:
        list of {"medicine": str, "dosage": str, "frequency": str, "duration": str}
        or None on failure
    """
    return _read_full_prescription_internal(pil_image, include_layout=False)


def read_full_prescription_with_layout(pil_image: Image.Image) -> list | None:
    """
    Same as read_full_prescription(), plus an approximate 'y_percent' (0-100)
    vertical position for each extracted medicine line so the UI can crop/highlight it.
    """
    return _read_full_prescription_internal(pil_image, include_layout=True)


def should_use_fallback(crnn_confidence: float) -> bool:
    """Whether the CRNN confidence is low enough to trigger the vision fallback."""
    return crnn_confidence < _CONFIDENCE_THRESHOLD
