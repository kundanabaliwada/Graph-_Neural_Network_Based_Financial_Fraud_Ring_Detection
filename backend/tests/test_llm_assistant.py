import httpx
from fastapi.testclient import TestClient

from app.config import Settings, env_file_candidates, settings
from app.main import app
from app.services import llm


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


def _client_with_run():
    client = TestClient(app)
    client.__enter__()
    demo = client.post("/api/datasets/demo", json={"seed": 42, "name": "LLM assistant demo"})
    run = client.post("/api/runs", json={"dataset_id": demo.json()["id"], "model_name": "graphsage", "seed": 42})
    assert run.status_code == 200, run.text
    return client, run.json()["id"]


def test_env_file_paths_are_absolute_and_environment_overrides_file(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text("LLM_API_KEY=from-file\nLLM_MODEL=file-model\nLLM_PROVIDER=gemini\n", encoding="utf-8")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    loaded = Settings(_env_file=env_path)
    assert loaded.llm_api_key == "from-file"
    assert loaded.llm_model == "env-model"
    assert all(path.is_absolute() for path in env_file_candidates())


def test_missing_key_uses_knowledge_mode_without_alarm_text():
    with TestClient(app) as client:
        status = client.get("/api/assistant/status")
        assert status.status_code == 200
        body = status.json()
        assert body["mode"] == "knowledge"
        assert body["llm_configured"] is False
        assert body["provider"] is None
        assert "api_key" not in body
        assert "LLM_API_KEY" not in str(body)
        chat = client.post("/api/assistant/chat", json={"message": "How does GraphSAGE work?"})
        assert chat.status_code == 200, chat.text
        answer = chat.json()
        assert answer["source"] == "knowledge"
        assert "GraphSAGE" in answer["answer"]
        assert "No LLM API key is configured" not in answer["answer"]


def test_database_retrieval_uses_stored_run():
    client, run_id = _client_with_run()
    try:
        chat = client.post("/api/assistant/chat", json={"message": "Summarize the latest detection run."})
        assert chat.status_code == 200, chat.text
        body = chat.json()
        assert body["source"] == "retrieved"
        assert run_id in body["answer"]
        assert "precision" in body["answer"].lower()
    finally:
        client.__exit__(None, None, None)


def test_empty_and_long_messages_are_rejected():
    with TestClient(app) as client:
        empty = client.post("/api/assistant/chat", json={"message": ""})
        assert empty.status_code == 422
        blank = client.post("/api/assistant/chat", json={"message": "   "})
        assert blank.status_code == 422
        long = client.post("/api/assistant/chat", json={"message": "a" * 2001})
        assert long.status_code == 422


def test_llm_response_generation_uses_retrieved_context(monkeypatch):
    settings.llm_api_key = "test-key"
    captured = {}

    def fake_request(method, url, headers=None, json=None, timeout=None):
        captured["method"] = method
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        if method == "GET":
            return FakeResponse(200, {"name": "models/gemini-2.5-flash"})
        return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "GraphSAGE scored the stored run."}]}}]})

    monkeypatch.setattr(llm.httpx, "request", fake_request)
    client, run_id = _client_with_run()
    try:
        status = client.get("/api/assistant/status")
        assert status.json()["mode"] == "llm"
        assert status.json()["provider"] == "gemini"
        assert "test-key" not in status.text
        chat = client.post("/api/assistant/chat", json={"message": "Summarize the latest detection run."})
        assert chat.status_code == 200, chat.text
        body = chat.json()
        assert body["source"] == "llm"
        assert body["answer"] == "GraphSAGE scored the stored run."
        assert run_id in captured["json"]["contents"][0]["parts"][0]["text"]
        assert captured["headers"]["x-goog-api-key"] == "test-key"
        assert "test-key" not in captured["url"]
    finally:
        client.__exit__(None, None, None)


def test_invalid_key_falls_back_with_clear_error(monkeypatch):
    settings.llm_api_key = "bad-key"

    def fake_request(method, url, headers=None, json=None, timeout=None):
        return FakeResponse(401, {"error": {"message": "bad-key"}})

    monkeypatch.setattr(llm.httpx, "request", fake_request)
    with TestClient(app) as client:
        status = client.get("/api/assistant/status")
        assert status.json()["mode"] == "unavailable"
        assert "rejected the API key" in status.json()["detail"]
        assert "bad-key" not in status.text
        chat = client.post("/api/assistant/chat", json={"message": "How does GraphSAGE work?"})
        assert chat.status_code == 200
        assert chat.json()["source"] == "knowledge"
        assert "rejected the API key" in chat.json()["answer"]
        assert "bad-key" not in chat.text


def test_invalid_model_timeout_and_provider_unavailable(monkeypatch):
    settings.llm_api_key = "test-key"

    def missing_model(method, url, headers=None, json=None, timeout=None):
        return FakeResponse(404, {})

    monkeypatch.setattr(llm.httpx, "request", missing_model)
    with TestClient(app) as client:
        status = client.get("/api/assistant/status")
        assert "model name was not found" in status.json()["detail"]

    def timed_out(method, url, headers=None, json=None, timeout=None):
        raise httpx.TimeoutException("slow")

    llm._status_cache["payload"] = None
    monkeypatch.setattr(llm.httpx, "request", timed_out)
    with TestClient(app) as client:
        status = client.get("/api/assistant/status")
        assert "timed out" in status.json()["detail"]

    def unreachable(method, url, headers=None, json=None, timeout=None):
        raise httpx.ConnectError("offline")

    llm._status_cache["payload"] = None
    monkeypatch.setattr(llm.httpx, "request", unreachable)
    with TestClient(app) as client:
        chat = client.post("/api/assistant/chat", json={"message": "What does NeuroTrace do?"})
        assert chat.status_code == 200
        assert "could not be reached" in chat.json()["answer"]
        assert chat.json()["source"] == "knowledge"


def test_empty_model_response_falls_back(monkeypatch):
    settings.llm_api_key = "test-key"

    def fake_request(method, url, headers=None, json=None, timeout=None):
        if method == "GET":
            return FakeResponse(200, {"name": "models/gemini-2.5-flash"})
        return FakeResponse(200, {"candidates": []})

    monkeypatch.setattr(llm.httpx, "request", fake_request)
    with TestClient(app) as client:
        chat = client.post("/api/assistant/chat", json={"message": "What does NeuroTrace do?"})
        assert chat.status_code == 200
        assert "empty answer" in chat.json()["answer"]
        assert chat.json()["source"] == "knowledge"
