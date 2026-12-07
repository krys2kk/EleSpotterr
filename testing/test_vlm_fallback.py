"""Gemini fallback, cached model check and /health, /identify answers. Run by pytest."""
# Praca: podrozdz. 6.2 „Testy jednostkowe”; pkt 4.1.4 „Konfiguracja i obsługa kluczy API”; podrozdz. 3.5 „Interfejs programistyczny”

import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import api, pipeline, vlm

MAIN, SPARE = (c.model for c in vlm.FALLBACK_CONFIGS)


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(pipeline, "_status", {})
    monkeypatch.setattr(pipeline, "_status_time", 0.0)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())


def _answer(model):
    return vlm.VlmResponse(raw_text="", model=model, latency_s=0.0)


def test_timeout_moves_on_to_the_next_model(monkeypatch):
    monkeypatch.setattr(vlm, "check_model", lambda client, model: None)
    tried = []

    def query(client, image, mime, config):
        tried.append(config.model)
        if config.model == MAIN:
            raise httpx.ReadTimeout("timed out")
        return _answer(config.model)

    monkeypatch.setattr(vlm, "query", query)
    assert pipeline._ask_vlm(b"", "image/jpeg").model == SPARE
    assert tried == [MAIN, SPARE]


def test_model_failing_the_check_is_skipped(monkeypatch):
    def check(client, model):
        if model == MAIN:
            raise httpx.ConnectError("no route")

    monkeypatch.setattr(vlm, "check_model", check)
    tried = []
    monkeypatch.setattr(vlm, "query", lambda c, i, m, config: tried.append(config.model) or _answer(config.model))
    assert pipeline._ask_vlm(b"", "image/jpeg").model == SPARE
    assert tried == [SPARE]


def test_all_models_down_gives_503(monkeypatch):
    monkeypatch.setattr(vlm, "check_model", lambda client, model: None)

    def query(client, image, mime, config):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(vlm, "query", query)
    jpeg = b"\xff\xd8" + b"\x00" * 20
    monkeypatch.setattr(pipeline, "load_image_from_bytes", lambda data: type("I", (), {"width": 10, "height": 10})())
    r = TestClient(api.app).post("/identify", files={"file": ("a.jpg", jpeg, "image/jpeg")})
    assert r.status_code == 503 and MAIN in r.json()["detail"] and SPARE in r.json()["detail"]


def test_health_reports_gemini(monkeypatch):
    monkeypatch.setattr(vlm, "check_model", lambda client, model: None)
    body = TestClient(api.app).get("/health").json()
    assert body["status"] == "ok" and body["gemini"]["available"] is True

    def down(client, model):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(pipeline, "_status", {})
    monkeypatch.setattr(vlm, "check_model", down)
    body = TestClient(api.app).get("/health").json()
    assert body["status"] == "ok" and body["gemini"]["available"] is False


def test_check_is_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(vlm, "check_model", lambda client, model: calls.append(model))
    pipeline.gemini_status()
    pipeline.gemini_status()
    assert calls == [MAIN, SPARE]
