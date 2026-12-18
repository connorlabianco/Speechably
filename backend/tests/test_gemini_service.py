"""Gemini client behaviour with a fake client: 429 backoff, 404 fall-through, large-audio upload."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("google.genai")
from google.genai import errors  # noqa: E402

from services import gemini_service as gs  # noqa: E402
from services.gemini_service import GeminiError, GeminiService  # noqa: E402

KEY = "k" * 30


def api_error(code, message="boom"):
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "message": message}})


class Resp:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, script):
        self.script = list(script)    # items: Exception to raise, or text to return
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return Resp(item)


class FakeFiles:
    def __init__(self):
        self.uploaded, self.deleted = [], []

    def upload(self, file, config):
        data = file.read()
        self.uploaded.append((len(data), config.mime_type))
        return type("F", (), {"name": "files/abc", "uri": "u"})()

    def delete(self, name):
        self.deleted.append(name)


def make(script):
    sleeps = []
    svc = GeminiService(KEY, sleep=sleeps.append)
    svc.client = type("C", (), {})()
    svc.client.models = FakeModels(script)
    svc.client.files = FakeFiles()
    return svc, sleeps


def test_default_model_lists():
    assert gs.DEFAULT_MODELS[0] == "gemini-3.6-flash"
    assert gs.LITE_MODELS[:3] == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]


def test_429_is_retried_with_exponential_backoff_then_succeeds():
    svc, sleeps = make([api_error(429), api_error(429), api_error(429), "ok"])
    assert svc._call("hi") == "ok"
    assert sleeps == [2, 4, 8]
    assert len(svc.client.models.calls) == 4
    assert len({m for m, _ in svc.client.models.calls}) == 1    # same model throughout


def test_429_beyond_retries_raises_quota_error():
    svc, sleeps = make([api_error(429)] * 5)
    with pytest.raises(GeminiError) as ei:
        svc._call("hi")
    assert ei.value.code == "quota" and ei.value.status == 429
    assert sleeps == [2, 4, 8]


def test_404_falls_through_to_next_model_without_sleeping():
    svc, sleeps = make([api_error(404, "model not found"), "ok"])
    assert svc._call("hi") == "ok"
    models = [m for m, _ in svc.client.models.calls]
    assert models[0] == gs.DEFAULT_MODELS[0] and models[1] == gs.DEFAULT_MODELS[1]
    assert sleeps == []


def test_invalid_key_is_not_retried():
    svc, sleeps = make([api_error(403, "API key not valid")])
    with pytest.raises(GeminiError) as ei:
        svc._call("hi")
    assert ei.value.code == "invalid_key" and sleeps == []


TRANSCRIPT = '{"language": "en", "utterances": [{"start": 0, "end": 2, "text": "hello"}]}'


def test_small_audio_is_sent_inline():
    svc, _ = make([TRANSCRIPT])
    out = svc.transcribe(b"\0" * 1000, 5.0)
    assert out["utterances"][0]["text"] == "hello"
    assert svc.client.files.uploaded == []
    first = svc.client.models.calls[0][1][0]
    assert getattr(first, "inline_data", None) is not None


def test_audio_over_18mb_goes_through_files_api_and_is_cleaned_up():
    big = b"\0" * (gs.INLINE_AUDIO_LIMIT + 1)
    svc, _ = make([TRANSCRIPT])
    out = svc.transcribe(big, 900.0)
    assert out["utterances"][0]["text"] == "hello"
    assert svc.client.files.uploaded == [(len(big), "audio/mp3")]
    first = svc.client.models.calls[0][1][0]
    assert first.name == "files/abc"                      # the file object, not inline bytes
    assert svc.client.files.deleted == ["files/abc"]


def test_upload_is_deleted_even_when_generation_fails():
    big = b"\0" * (gs.INLINE_AUDIO_LIMIT + 1)
    svc, _ = make([api_error(403, "API key not valid")])
    with pytest.raises(GeminiError):
        svc.transcribe(big, 900.0)
    assert svc.client.files.deleted == ["files/abc"]
