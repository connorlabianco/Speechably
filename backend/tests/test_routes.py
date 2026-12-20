"""API behaviour in keyless mode. Real Flask app with a throwaway SQLite DB; jobs and models are faked."""
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("flask_login")
pytest.importorskip("flask_sqlalchemy")
pytest.importorskip("flask_cors")
pytest.importorskip("authlib")
pytest.importorskip("google.genai")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEECHABLY_EAGER_APP", "0")
    monkeypatch.setenv("PRELOAD_MODEL", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("SECRET_KEY", "test")
    monkeypatch.setenv("AUTH_MODE", "guest")
    monkeypatch.delenv("SERVER_GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("KEYLESS_MODE", raising=False)
    monkeypatch.delenv("TEXT_AFFECT_MODEL", raising=False)
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    import app as app_module
    flask_app = app_module.create_app()
    flask_app.config["TESTING"] = True
    c = flask_app.test_client()
    assert c.post("/api/guest-login").status_code == 200
    return c


@pytest.fixture
def jobs_stub(monkeypatch):
    from services import jobs
    submitted = []
    monkeypatch.setattr(jobs, "submit", lambda uid, fn: submitted.append(fn) or "job-1")
    return submitted


def upload(client, headers=None):
    return client.post("/api/upload", headers=headers or {},
                       data={"file": (io.BytesIO(b"RIFF....WAVE"), "talk.wav")},
                       content_type="multipart/form-data")


def test_upload_without_key_is_accepted_in_keyless_mode(client, jobs_stub):
    r = upload(client)
    assert r.status_code == 202 and r.get_json() == {"job_id": "job-1"}
    assert len(jobs_stub) == 1


def test_upload_passes_no_key_to_the_pipeline(client, jobs_stub, monkeypatch, tmp_path):
    from services import pipeline
    seen = {}

    def fake_analyze(path, work_dir, api_key, progress, **kw):
        seen["key"] = api_key
        raise RuntimeError("stop here")
    monkeypatch.setattr(pipeline, "analyze_upload", fake_analyze)
    assert upload(client).status_code == 202
    with pytest.raises(RuntimeError):
        jobs_stub[0](lambda *a: None)
    assert seen["key"] is None


def test_upload_with_key_is_still_accepted(client, jobs_stub):
    assert upload(client, {"X-Gemini-Key": "k" * 30}).status_code == 202


def test_upload_with_malformed_key_is_rejected(client, jobs_stub):
    r = upload(client, {"X-Gemini-Key": "short"})
    assert r.status_code == 401 and r.get_json()["code"] == "missing_key"


def test_upload_without_key_needs_key_when_keyless_disabled(client, jobs_stub, monkeypatch):
    monkeypatch.setenv("KEYLESS_MODE", "0")
    r = upload(client)
    assert r.status_code == 401 and r.get_json()["code"] == "missing_key"
    assert jobs_stub == []


def test_chat_without_key_is_400_missing_key(client):
    r = client.post("/api/chat", json={"mode": "coach", "messages": [{"role": "user", "content": "hi"}]})
    body = r.get_json()
    assert r.status_code == 400 and body["code"] == "missing_key"
    assert "Gemini" in body["error"] and "chat" in body["error"]


def test_practice_chat_and_conversation_analysis_without_key_are_400(client):
    r = client.post("/api/chat", json={"mode": "practice", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400 and r.get_json()["code"] == "missing_key"
    r = client.post("/api/analyze-conversation", json={"conversation_transcript": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})
    assert r.status_code == 400 and r.get_json()["code"] == "missing_key"


def test_chat_with_key_reaches_gemini(client, monkeypatch):
    from api import routes

    class Fake:
        def __init__(self, key):
            assert key == "k" * 30

        def chat(self, messages, context, mode):
            return "hello back"
    monkeypatch.setattr(routes, "GeminiService", Fake)
    r = client.post("/api/chat", headers={"X-Gemini-Key": "k" * 30},
                    json={"mode": "coach", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.get_json() == {"response": "hello back"}


def test_capabilities_defaults(client):
    r = client.get("/api/capabilities")
    body = r.get_json()
    assert r.status_code == 200
    assert body["keyless"] is True and body["text_model"] is None
    assert body["whisper_model"] == "base.en"
    assert body["gemini_models"][0] == "gemini-3.6-flash"


def test_capabilities_reflect_env_and_text_model(client, monkeypatch):
    from services import text_affect
    monkeypatch.setenv("KEYLESS_MODE", "0")
    monkeypatch.setenv("WHISPER_MODEL", "small.en")
    monkeypatch.setattr(text_affect, "get_text_affect_model",
                        lambda: type("T", (), {"configured": True, "model_id": "me/text-vad"})())
    body = client.get("/api/capabilities").get_json()
    assert body["keyless"] is False and body["whisper_model"] == "small.en"
    assert body["text_model"] == "me/text-vad"


def test_fusion_config_is_loaded_with_unknown_keys_ignored(tmp_path, monkeypatch):
    import json
    cfg = tmp_path / "fusion.json"
    cfg.write_text(json.dumps({"p_threshold": 0.7, "gmm_congruent": [0.1, 0.05], "from_the_future": 1}))
    monkeypatch.setenv("SPEECHABLY_EAGER_APP", "0")
    monkeypatch.setenv("PRELOAD_MODEL", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 't.db'}")
    monkeypatch.setenv("FUSION_CONFIG_PATH", str(cfg))
    import app as app_module
    loaded = app_module.create_app().config["FUSION_CONFIG"]
    assert loaded.p_threshold == 0.7 and loaded.gmm_congruent == (0.1, 0.05)

def test_account_delete_needs_intent_and_clears_login(client):
    assert client.delete('/api/account').status_code == 403
    assert client.delete('/api/account', headers={'X-Speechably-Action': 'delete'}).status_code == 204
    assert client.get('/api/user').status_code == 401


def test_missing_models_are_visible(client):
    data = client.get('/api/models').get_json()
    assert data['text'] == 'unconfigured'
    assert data['ready'] is False
