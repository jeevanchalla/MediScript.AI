"""Unit tests for Ollama integration in llm_client and vision_ocr."""

from PIL import Image
import pytest
import requests

from chatbot import llm_client, vision_ocr


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = str(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def test_ask_llm_ollama_formats_chat_request(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "gemma3:4b")
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return _FakeResponse({"message": {"content": "Take once daily."}})

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    reply = llm_client.ask_llm("SYSTEM", [{"role": "user", "content": "How often?"}])
    assert reply == "Take once daily."
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["model"] == "gemma3:4b"
    assert captured["json"]["messages"][0] == {"role": "system", "content": "SYSTEM"}


def test_ask_llm_ollama_missing_model_raises_helpful_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(
        llm_client.requests,
        "post",
        lambda url, json, timeout: _FakeResponse({"error": "model not found"}, status_code=404),
    )
    with pytest.raises(RuntimeError, match="ollama pull"):
        llm_client.ask_llm("SYSTEM", [{"role": "user", "content": "hi"}])


def test_vision_ocr_ollama_crop_and_full_prescription(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_VISION_MODEL", "gemma3:4b")
    img = Image.new("RGB", (64, 32), color="white")

    monkeypatch.setattr(
        vision_ocr.requests,
        "post",
        lambda url, json, timeout: _FakeResponse({"message": {"content": '"Paracetamol 500mg"'}}),
    )
    crop_res = vision_ocr.read_single_crop(img)
    assert crop_res == {"text": "Paracetamol 500mg", "confidence": 0.85}

    monkeypatch.setattr(
        vision_ocr.requests,
        "post",
        lambda url, json, timeout: _FakeResponse(
            {"message": {"content": '```json\n[{"medicine": "Metformin", "dosage": "500 mg", "frequency": "BD", "duration": "30 days"}]\n```'}}
        ),
    )
    full_res = vision_ocr.read_full_prescription(img)
    assert full_res == [{"medicine": "Metformin", "dosage": "500 mg", "frequency": "BD", "duration": "30 days"}]


def test_ollama_connect_url_normalizes_localhost_only():
    assert llm_client.ollama_connect_url("http://localhost:11434/") == "http://127.0.0.1:11434"
    assert llm_client.ollama_connect_url("https://localhost/ollama") == "https://127.0.0.1/ollama"
    assert llm_client.ollama_connect_url("http://localhost.localdomain:11434") == "http://localhost.localdomain:11434"
    assert llm_client.ollama_connect_url("http://192.168.1.10:11434") == "http://192.168.1.10:11434"
