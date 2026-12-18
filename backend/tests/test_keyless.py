"""
Keyless mode: analysis with no Gemini key, rule-based feedback and the Whisper
segment splitter. Whisper, the text model and Gemini are replaced with fakes
(no network, no torch).
"""
import os
import subprocess
import sys
import wave

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services import feedback_rules, pipeline  # noqa: E402
from services.fusion import FusionConfig  # noqa: E402
from services.gemini_service import GeminiError  # noqa: E402
from services.transcribe_local import split_segment  # noqa: E402

SR = 16000
CFG = FusionConfig()
FEEDBACK_KEYS = {"summary", "strengths", "improvement_areas", "coaching_tips", "delivery_alignment"}
HAS_FFMPEG = subprocess.run(["which", "ffmpeg"], capture_output=True).returncode == 0


def tone_track(spec, noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for secs, amp, f0 in spec:
        t = np.arange(int(secs * SR)) / SR
        parts.append(amp * np.sin(2 * np.pi * f0 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t)) if amp else 0 * t)
    x = np.concatenate(parts)
    return (x + noise * rng.standard_normal(len(x))).astype(np.float32)


def write_wav(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def raw_for(cal):
    return {d: CFG.acoustic_mean[d] + (cal[d] - 0.5) / CFG.spread * CFG.acoustic_std[d]
            for d in ("valence", "arousal", "dominance")}


class FakeAcoustic:
    model_id = "fake-acoustic"

    def predict_windows(self, audio, windows):
        return raw_for({"valence": 0.4, "arousal": 0.2, "dominance": 0.45})   # flat voice


class FakeWhisper:
    model_name = "fake.en"

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, duration=None):
        self.calls += 1
        assert isinstance(audio, np.ndarray) and audio.size > SR
        return {"language": "en", "utterances": [
            {"start": 0.3, "end": 3.5, "text": "I am so excited to show you this um"},
            {"start": 4.0, "end": 7.7, "text": "Our revenue went up by forty percent"}]}


class FakeTextModel:
    configured = True
    model_id = "fake-text"

    def rate(self, texts):
        base = {"lexical_intensity": 0.9, "sarcasm_possible": False, "emotion": None,
                "confidence": 0.85, "rater": "local"}
        return [dict(base, valence=0.9, arousal=0.85, dominance=0.6),
                dict(base, valence=0.7, arousal=0.5, dominance=0.6, lexical_intensity=0.5)][:len(texts)]


class ExplodingGemini:
    def __init__(self, key):
        raise AssertionError("Gemini must not be used in keyless mode")


@pytest.fixture
def wav(tmp_path):
    x = tone_track([(0.4, 0, 0), (3.0, 0.3, 140), (0.7, 0, 0), (3.5, 0.25, 120), (0.5, 0, 0)])
    src = str(tmp_path / "talk.wav")
    write_wav(src, x)
    return src


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("WORDS_RATER", raising=False)
    monkeypatch.setattr(pipeline, "get_acoustic_model", lambda: FakeAcoustic())


# --------------------------------------------------------- keyless pipeline
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
@pytest.mark.parametrize("key", [None, ""])
def test_keyless_end_to_end_uses_local_providers(tmp_path, wav, monkeypatch, key):
    whisper = FakeWhisper()
    monkeypatch.setattr(pipeline, "GeminiService", ExplodingGemini)
    monkeypatch.setattr(pipeline, "get_local_transcriber", lambda: whisper)
    monkeypatch.setattr(pipeline, "get_text_affect_model", lambda: FakeTextModel())
    result = pipeline.analyze_upload(wav, str(tmp_path / "work"), key)

    assert whisper.calls == 1
    method = result["affect"]["method"]
    assert method["transcription"] == "whisper (fake.en)"
    assert method["words_model"] == "local (fake-text)"
    assert method["feedback"] == "rules"
    assert method["fusion"] == "residual model: voice vs. what these words predict (fusion.py)"
    utts = result["affect"]["utterances"]
    assert len(utts) == 2 and utts[0]["status"] == "incongruent"   # excited words, flat voice
    assert set(result["gemini_analysis"]) == FEEDBACK_KEYS
    assert result["gemini_analysis"]["summary"]
    assert any(a.startswith("At 0:00") for a in result["gemini_analysis"]["improvement_areas"])
    assert set(result) >= {"emotion_segments", "transcription_data", "gemini_analysis", "emotion_metrics",
                           "speech_clarity", "wps_data", "affect", "duration"}
    assert result["speech_clarity"]["filler_count"] == 1


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_keyless_without_text_model_is_single_channel_with_warning(tmp_path, wav, monkeypatch):
    class Unconfigured:
        configured = False
        model_id = ""

    monkeypatch.setattr(pipeline, "GeminiService", ExplodingGemini)
    monkeypatch.setattr(pipeline, "get_local_transcriber", lambda: FakeWhisper())
    monkeypatch.setattr(pipeline, "get_text_affect_model", lambda: Unconfigured())
    result = pipeline.analyze_upload(wav, str(tmp_path / "work"), None)
    assert result["affect"]["method"]["words_model"] == "none"
    assert all(u["status"] == "single_channel" for u in result["affect"]["utterances"])
    assert any("words were not" in w for w in result["affect"]["warnings"])
    assert set(result["gemini_analysis"]) == FEEDBACK_KEYS
    assert "not checked" in result["gemini_analysis"]["delivery_alignment"]


class FakeGemini:
    transcribe_error = None
    rate_calls = 0

    def __init__(self, key):
        assert key == "k" * 30

    def transcribe(self, audio, duration):
        if self.transcribe_error:
            raise self.transcribe_error
        return FakeWhisper().transcribe(np.zeros(SR * 2, dtype=np.float32))

    def rate_text_affect(self, texts):
        type(self).rate_calls += 1
        return FakeTextModel().rate(texts)

    def coaching_feedback(self, fused, summary, pace):
        return {"summary": "from gemini", "strengths": [], "improvement_areas": [], "coaching_tips": [],
                "delivery_alignment": ""}


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_gemini_transcription_failure_falls_back_to_whisper(tmp_path, wav, monkeypatch):
    class Failing(FakeGemini):
        transcribe_error = GeminiError("model overloaded", 502, "gemini_error")

    whisper = FakeWhisper()
    monkeypatch.setattr(pipeline, "GeminiService", Failing)
    monkeypatch.setattr(pipeline, "get_local_transcriber", lambda: whisper)
    monkeypatch.setattr(pipeline, "get_text_affect_model", lambda: type("T", (), {"configured": False, "model_id": ""})())
    result = pipeline.analyze_upload(wav, str(tmp_path / "work"), "k" * 30)
    assert whisper.calls == 1
    assert result["affect"]["method"]["transcription"].startswith("whisper")
    assert result["affect"]["method"]["words_model"] == "gemini (text only)"
    assert result["affect"]["method"]["feedback"] == "gemini"
    assert any("Gemini transcription failed" in w for w in result["affect"]["warnings"])


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_key_errors_are_not_masked_by_whisper(tmp_path, wav, monkeypatch):
    class Quota(FakeGemini):
        transcribe_error = GeminiError("quota", 429, "quota")

    monkeypatch.setattr(pipeline, "GeminiService", Quota)
    monkeypatch.setattr(pipeline, "get_local_transcriber", lambda: FakeWhisper())
    with pytest.raises(GeminiError) as ei:
        pipeline.analyze_upload(wav, str(tmp_path / "work"), "k" * 30)
    assert ei.value.code == "quota"


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_local_words_failure_falls_back_to_gemini(tmp_path, wav, monkeypatch):
    class Broken(FakeTextModel):
        def rate(self, texts):
            raise RuntimeError("weights missing")

    FakeGemini.rate_calls = 0
    monkeypatch.setenv("WORDS_RATER", "local")
    monkeypatch.setattr(pipeline, "GeminiService", FakeGemini)
    monkeypatch.setattr(pipeline, "get_text_affect_model", lambda: Broken())
    result = pipeline.analyze_upload(wav, str(tmp_path / "work"), "k" * 30)
    assert FakeGemini.rate_calls == 1
    assert result["affect"]["method"]["words_model"] == "gemini (text only)"
    assert any("Local text model failed" in w for w in result["affect"]["warnings"])


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_words_rater_env_local_beats_gemini_key(tmp_path, wav, monkeypatch):
    FakeGemini.rate_calls = 0
    monkeypatch.setenv("WORDS_RATER", "local")
    monkeypatch.setattr(pipeline, "GeminiService", FakeGemini)
    monkeypatch.setattr(pipeline, "get_text_affect_model", lambda: FakeTextModel())
    result = pipeline.analyze_upload(wav, str(tmp_path / "work"), "k" * 30)
    assert FakeGemini.rate_calls == 0
    assert result["affect"]["method"]["words_model"] == "local (fake-text)"


# ---------------------------------------------------------- feedback rules
def utt(start, end, text, n_words, voice_arousal=0.5, fillers=0, status="congruent"):
    return {"start": start, "end": end, "text": text, "n_words": n_words,
            "wps": round(n_words / (end - start), 2), "fillers": fillers, "status": status,
            "voice": {"valence": 0.5, "arousal": voice_arousal, "dominance": 0.5},
            "words": {"valence": 0.5, "arousal": 0.5, "dominance": 0.5}}


def test_feedback_rules_flags_fast_fillers_and_conflict_with_timestamps():
    fused = [utt(60, 66, "so um uh we just need to go through the plan quickly", 25, 0.5, fillers=3),
             utt(66, 70, "this is fine", 5, 0.5),
             utt(80, 86, "the quarter was fine and we did well in sales", 14, 0.5)]
    summary = {"voice_energy_variation": 0.02, "incongruent_share": 0.3, "voice_adds_share": 0.0,
               "top_conflicts": [{"start": 80.0, "end": 86.0, "text": "the quarter was fine",
                                  "type": "flat_delivery", "message": "Your words sounded upbeat but your voice stayed flat.",
                                  "strength": 0.6}]}
    pace = {"avg_wps": 3.6, "pace_in_range_share": 0.2, "filler_rate_per_100_words": 9.0, "filler_count": 3,
            "long_pauses": 4, "total_words": 44}
    fb = feedback_rules.coaching_feedback(fused, summary, pace)
    assert set(fb) == FEEDBACK_KEYS
    text = " ".join(fb["improvement_areas"] + fb["coaching_tips"])
    assert "3.6 words per second" in text
    assert "1:00" in text            # fastest utterance and filler hotspot
    assert "1:20" in text            # the conflict timestamp
    assert "voice stayed flat" in text
    assert "30%" in fb["delivery_alignment"]
    assert "4 silences" in text
    assert "flat" in text            # low energy variation
    assert all(isinstance(x, str) for k in ("strengths", "improvement_areas", "coaching_tips") for x in fb[k])


def test_feedback_rules_celebrates_clean_delivery():
    fused = [utt(0, 4, "welcome everyone to the review", 10, 0.4), utt(5, 9, "revenue grew by forty percent", 10, 0.7),
             utt(10, 14, "and here is why that matters", 10, 0.3), utt(15, 19, "thank you all", 10, 0.8)]
    summary = {"voice_energy_variation": 0.15, "incongruent_share": 0.0, "voice_adds_share": 0.3, "top_conflicts": []}
    pace = {"avg_wps": 2.5, "pace_in_range_share": 0.95, "filler_rate_per_100_words": 0.0, "filler_count": 0,
            "long_pauses": 0, "total_words": 120}
    fb = feedback_rules.coaching_feedback(fused, summary, pace)
    s = " ".join(fb["strengths"])
    assert "2.5 words per second" in s and "No reliable tone-versus-words" in s and "30%" in s
    assert fb["improvement_areas"] and fb["coaching_tips"]


def test_feedback_rules_handles_empty_summary():
    fb = feedback_rules.coaching_feedback([], {"utterances": 0}, {})
    assert set(fb) == FEEDBACK_KEYS and fb["summary"]


# -------------------------------------------------------- whisper splitting
def words(spec):
    return [{"word": w, "start": s, "end": e} for w, s, e in spec]


def test_split_segment_keeps_short_segments_whole():
    out = split_segment(0.0, 5.0, " Hello there.", words([(" Hello", 0, 1), (" there.", 1, 2)]))
    assert out == [{"start": 0.0, "end": 5.0, "text": "Hello there."}]


def test_split_segment_breaks_long_segments_at_sentence_punctuation():
    w = words([(" First", 0.0, 1.0), (" sentence", 1.0, 3.0), (" ends.", 3.0, 5.0),
               (" Second", 5.2, 7.0), (" one", 7.0, 8.0), (" here?", 8.0, 9.5),
               (" Third", 9.8, 11.0), (" bit", 11.0, 12.5)])
    out = split_segment(0.0, 12.5, " First sentence ends. Second one here? Third bit", w)
    assert [u["text"] for u in out] == ["First sentence ends.", "Second one here?", "Third bit"]
    assert out[1]["start"] == 5.2 and out[1]["end"] == 9.5


def test_split_segment_without_words_or_punctuation_stays_whole():
    assert len(split_segment(0, 20, "no punctuation anywhere " * 5, None)) == 1
    w = words([(f" w{i}", i, i + 1) for i in range(20)])
    assert len(split_segment(0, 20, "x", w)) == 1
