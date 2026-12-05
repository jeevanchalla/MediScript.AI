"""
llm_client.py
-------------
Chat LLM client supporting local Ollama (default) or Hugging Face Inference Providers.
"""

import os
import re
import requests
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_HF_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


def _provider() -> str:
    return os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()


def _ollama_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def ollama_connect_url(base_url: str | None = None) -> str:
    """Resolve `localhost` to `127.0.0.1` to avoid Windows IPv6 `::1` fallback delays."""
    url = (base_url if base_url is not None else _ollama_url()).rstrip("/")
    return re.sub(r"^(https?://)localhost(?=(?::\d+)?(?:/|$))", r"\g<1>127.0.0.1", url, flags=re.IGNORECASE)


def _has_hf_token() -> bool:
    token = os.environ.get("HF_TOKEN", "").strip()
    return bool(token) and token != "your_hugging_face_token_here"


def is_llm_available() -> bool:
    """Return True if the configured LLM backend (or HF fallback) is ready."""
    if _provider() == "huggingface":
        return _has_hf_token()
    try:
        resp = requests.get(f"{ollama_connect_url()}/api/tags", timeout=2.5)
        if resp.ok and (resp.json().get("models") or []):
            return True
    except requests.RequestException:
        pass
    return _has_hf_token()


def get_client() -> InferenceClient:
    """Return a Hugging Face InferenceClient when using the huggingface provider."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token or token == "your_hugging_face_token_here":
        raise RuntimeError(
            "HF_TOKEN is not set. Add your Hugging Face access token to .env "
            "or set LLM_PROVIDER=ollama to run locally."
        )
    return InferenceClient(api_key=token, provider="auto")


def _ask_hf(system_prompt: str, chat_history: list, model: str | None = None) -> str:
    hf_model = model or os.environ.get("HF_MODEL", DEFAULT_HF_MODEL)
    client = get_client()
    messages = [{"role": "system", "content": system_prompt}] + chat_history
    completion = client.chat.completions.create(
        model=hf_model,
        messages=messages,
        max_tokens=900,
        temperature=0.35,
    )
    return completion.choices[0].message.content


def _ask_ollama(system_prompt: str, chat_history: list, model: str) -> str:
    url = f"{ollama_connect_url()}/api/chat"
    messages = [{"role": "system", "content": system_prompt}] + chat_history
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.35,
            "num_predict": 900,
        },
    }
    try:
        resp = requests.post(url, json=payload, timeout=120)
    except requests.RequestException as exc:
        if _has_hf_token():
            return _ask_hf(system_prompt, chat_history)
        raise RuntimeError(
            f"Could not connect to Ollama at {_ollama_url()}. "
            f"Make sure Ollama is running and the model is pulled (`ollama pull {model}`)."
        ) from exc

    if resp.status_code == 404:
        raise RuntimeError(
            f"Ollama model '{model}' is not installed. Run: ollama pull {model}"
        )
    if not resp.ok:
        raise RuntimeError(f"Ollama error ({resp.status_code}): {resp.text[:300]}")

    data = resp.json()
    return (data.get("message") or {}).get("content", "")


def ask_llm(system_prompt: str, chat_history: list, model: str | None = None) -> str:
    """
    chat_history: list of {"role": "user"|"assistant", "content": str}
    (do not include the system message in it - it's added here).
    """
    if _provider() == "huggingface":
        return _ask_hf(system_prompt, chat_history, model=model)

    ollama_model = model or os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    return _ask_ollama(system_prompt, chat_history, ollama_model)
