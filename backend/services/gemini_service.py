"""
Gemini, bring-your-own-key (BYOK).

Each request carries the user's own Gemini API key in the X-Gemini-Key
header. The key is used for that request only. It is never stored, logged
or written to the database. Free-tier keys from Google AI Studio work.

Uses the current `google-genai` SDK. The older `google-generativeai`
package is deprecated.

Gemini has three separate jobs in the analysis, and they are kept apart on
purpose (see services/fusion.py):
  1. transcribe()       - hears the audio and returns a verbatim transcript
                          with timestamps. No emotion judgments.
  2. rate_text_affect() - sees only the text, never the audio, and rates
                          what the words convey. This is the independent
                          "words" channel.
  3. coaching_feedback()- receives the fused results and writes feedback.
"""
import io
import json
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

DEFAULT_MODELS = [
    m.strip() for m in os.environ.get(
        "GEMINI_MODELS", "gemini-3.6-flash,gemini-3-flash-preview,gemini-2.5-flash"
    ).split(",") if m.strip()
]
LITE_MODELS = [
    m.strip() for m in os.environ.get(
        "GEMINI_LITE_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash-lite"
    ).split(",") if m.strip()
] + DEFAULT_MODELS

# Inline requests are capped at 20 MB in total (audio + prompt). Above this size the
# audio goes through the Files API instead.
INLINE_AUDIO_LIMIT = 18 * 1024 * 1024
# Waits before each retry after an HTTP 429 (so up to 4 attempts per model).
RATE_LIMIT_BACKOFF = (2, 4, 8)

EMOTIONS = ["neutral", "happy", "excited", "proud", "grateful", "hopeful", "calm",
            "sad", "disappointed", "worried", "afraid", "angry", "frustrated",
            "surprised", "confused"]


class GeminiError(Exception):
    def __init__(self, message: str, status: int = 502, code: str = "gemini_error"):
        super().__init__(message)
        self.status = status
        self.code = code


# ----------------------------------------------------------------- schemas
class _Utt(BaseModel):
    start: float = Field(description="Start time in seconds from the beginning of the audio")
    end: float = Field(description="End time in seconds")
    text: str = Field(description="Verbatim words, including fillers like um, uh, like")


class _Transcript(BaseModel):
    language: str
    utterances: List[_Utt]


class _Affect(BaseModel):
    index: int
    valence: float = Field(description="0 = very negative, 0.5 = neutral, 1 = very positive")
    arousal: float = Field(description="0 = very calm/low energy, 0.5 = moderate, 1 = very excited/intense")
    dominance: float = Field(description="0 = uncertain/submissive, 0.5 = neutral, 1 = confident/assertive")
    emotion: str
    lexical_intensity: float = Field(description="0 = words carry no emotion (purely informational), 1 = explicitly emotional wording")
    sarcasm_possible: bool
    confidence: float = Field(description="How sure you are about this rating, 0-1")


class _AffectList(BaseModel):
    ratings: List[_Affect]


class _Feedback(BaseModel):
    summary: str
    strengths: List[str]
    improvement_areas: List[str]
    coaching_tips: List[str]
    delivery_alignment: str = Field(description="One or two sentences on how well tone matched words")


class _ConversationAnalysis(BaseModel):
    summary: str
    key_strengths: List[str]
    improvement_areas: List[str]
    conversational_flow_score: int
    topic_coherence: str
    engagement_level: str


# ----------------------------------------------------------------- client
class GeminiService:
    def __init__(self, api_key: Optional[str], sleep: Callable[[float], None] = time.sleep):
        self._sleep = sleep
        if not api_key or len(api_key) < 20:
            raise GeminiError("Add your Gemini API key (free from Google AI Studio) to continue.",
                              status=401, code="missing_key")
        from google import genai
        self._genai = genai
        self.client = genai.Client(api_key=api_key)

    def _generate(self, model: str, contents, config):
        """generate_content with exponential backoff on HTTP 429."""
        from google.genai import errors
        for attempt in range(len(RATE_LIMIT_BACKOFF) + 1):
            try:
                return self.client.models.generate_content(model=model, contents=contents, config=config)
            except errors.APIError as e:
                if getattr(e, "code", None) != 429 or attempt >= len(RATE_LIMIT_BACKOFF):
                    raise
                self._sleep(RATE_LIMIT_BACKOFF[attempt])

    def _call(self, contents, schema=None, models: Optional[List[str]] = None,
              temperature: float = 0.4, system: Optional[str] = None) -> str:
        from google.genai import errors, types
        last: Optional[Exception] = None
        for model in models or DEFAULT_MODELS:
            cfg: Dict[str, Any] = {"temperature": temperature}
            if system:
                cfg["system_instruction"] = system
            if schema is not None:
                cfg["response_mime_type"] = "application/json"
                cfg["response_schema"] = schema
            try:
                resp = self._generate(model, contents, types.GenerateContentConfig(**cfg))
                text = (resp.text or "").strip()
                if not text:
                    raise GeminiError("Gemini returned an empty response.", 502)
                return text
            except errors.APIError as e:
                code = getattr(e, "code", None)
                msg = str(getattr(e, "message", "") or e)
                if code in (401, 403) or "API key not valid" in msg or "API_KEY_INVALID" in msg:
                    raise GeminiError("Your Gemini API key was rejected. Check it in Settings.",
                                      401, "invalid_key")
                if code == 429:
                    raise GeminiError("Your Gemini free-tier quota is used up for now. "
                                      "Wait a minute (or until tomorrow for daily limits) and retry.",
                                      429, "quota")
                if code in (404,) or "not found" in msg.lower() or "not supported" in msg.lower():
                    last = e
                    continue  # try the next model in the list
                if code == 400 and schema is not None and "schema" in msg.lower():
                    # Fall back to prompt-only JSON if this model rejects the schema.
                    try:
                        cfg.pop("response_schema", None)
                        resp = self._generate(model, contents, types.GenerateContentConfig(**cfg))
                        return (resp.text or "").strip()
                    except errors.APIError as e2:
                        last = e2
                        continue
                last = e
                if code and code >= 500:
                    continue
                raise GeminiError(f"Gemini request failed ({code}): {msg[:200]}", 502)
        raise GeminiError(f"No available Gemini model worked ({type(last).__name__ if last else 'none'}). "
                          "Set GEMINI_MODELS to a model your key can use.", 502, "no_model")

    @staticmethod
    def _json(text: str) -> Any:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
            if m:
                return json.loads(m.group(0))
            raise GeminiError("Gemini returned malformed JSON.", 502, "bad_json")

    def check_key(self) -> bool:
        self._call("Reply with the single word: ok", models=LITE_MODELS, temperature=0)
        return True

    # ------------------------------------------------------- 1. transcription
    def transcribe(self, audio_bytes: bytes, duration: float, mime_type: str = "audio/mp3") -> Dict:
        from google.genai import types
        prompt = f"""Transcribe this recording of a person speaking. It is {duration:.1f} seconds long.

Rules:
- Verbatim: keep filler words (um, uh, er, like, you know), repetitions and false starts. Do not fix grammar.
- Split into utterances at natural pauses or sentence ends. Each utterance should be one sentence or clause, ideally 2-12 seconds.
- Give start and end in seconds from the start of the audio, as accurately as you can. Utterances must not overlap and must be in order.
- Mark unclear words as [inaudible]. Skip silence, music and non-speech.
- Do NOT describe tone or emotion. Words only."""
        uploaded = None
        if len(audio_bytes) > INLINE_AUDIO_LIMIT:
            uploaded = self.client.files.upload(
                file=io.BytesIO(audio_bytes), config=types.UploadFileConfig(mime_type=mime_type))
            audio_part = uploaded
        else:
            audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
        try:
            text = self._call([audio_part, prompt], schema=_Transcript, temperature=0.0)
        finally:
            if uploaded is not None:
                try:
                    self.client.files.delete(name=uploaded.name)
                except Exception:  # noqa: BLE001 - best effort; files expire on their own
                    pass
        data = self._json(text)
        utts = data.get("utterances", []) if isinstance(data, dict) else []
        return {"language": (data or {}).get("language", ""), "utterances": utts}

    # ---------------------------------------------- 2. text-only affect ratings
    def rate_text_affect(self, texts: List[str]) -> List[Optional[Dict]]:
        if not texts:
            return []
        numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts))
        prompt = f"""Below is a transcript split into numbered utterances. You can ONLY see the text.
Rate what the WORDS convey emotionally, as if read aloud in a perfectly flat voice. Do not guess how they were said.
Use the surrounding utterances for context (for example, irony or a running story).

For each utterance give:
- valence, arousal, dominance on 0-1 (0.5 = neutral)
- emotion: one of {", ".join(EMOTIONS)}
- lexical_intensity: how explicitly emotional the wording is (0 = purely informational, e.g. "the next slide shows Q3 revenue")
- sarcasm_possible: true only if the literal words could plausibly be sarcastic or ironic in context
- confidence 0-1

Utterances:
{numbered}"""
        text = self._call(prompt, schema=_AffectList, models=LITE_MODELS, temperature=0.1)
        data = self._json(text)
        ratings = data.get("ratings", []) if isinstance(data, dict) else data
        out: List[Optional[Dict]] = [None] * len(texts)
        for r in ratings or []:
            try:
                i = int(r.get("index"))
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(texts):
                out[i] = {
                    "valence": _clip01(r.get("valence")), "arousal": _clip01(r.get("arousal")),
                    "dominance": _clip01(r.get("dominance")),
                    "emotion": str(r.get("emotion", "neutral")).lower(),
                    "lexical_intensity": _clip01(r.get("lexical_intensity")),
                    "sarcasm_possible": bool(r.get("sarcasm_possible", False)),
                    "confidence": _clip01(r.get("confidence", 0.7)),
                }
        return out

    # ---------------------------------------------------- 3. coaching feedback
    def coaching_feedback(self, fused: List[Dict], summary: Dict, pace: Dict) -> Dict:
        lines = []
        for u in fused[:120]:
            v, w = u.get("voice"), u.get("words")
            lines.append(
                f"{_mmss(u['start'])}-{_mmss(u['end'])} | {u.get('wps', 0):.1f} wps | "
                f"voice A{_f(v, 'arousal')} V{_f(v, 'valence')} D{_f(v, 'dominance')} | "
                f"words V{_f(w, 'valence')} A{_f(w, 'arousal')} | {u['status']}"
                f"{' (' + u['conflict']['type'] + ')' if u.get('conflict') else ''} | \"{u.get('text', '')}\"")
        prompt = f"""You are an expert, encouraging public-speaking coach.

How to read the data:
- "voice" scores come from an audio-only model and "words" scores from the transcript only. Scale 0-1 (0.5 = neutral). A = arousal (energy), V = valence (positivity), D = dominance (assurance).
- status "incongruent" means tone and words clearly disagree and both signals were reliable. "uncertain" means they might disagree but one signal was weak, so do NOT make strong claims about those moments.
- Speaking rate: 2.0-3.0 words/second is a comfortable range for presentations.

Overall: {json.dumps(summary)}
Pace: {json.dumps(pace)}

Timeline:
{chr(10).join(lines)}

Write specific, kind, actionable feedback. Quote the speaker's own words when pointing at moments, with times like "around 1:20".
Treat tone-vs-words mismatches as the most valuable feedback when they exist, and say how to fix each one.
Plain text inside the JSON strings (no markdown)."""
        text = self._call(prompt, schema=_Feedback, temperature=0.5)
        data = self._json(text)
        return {
            "summary": data.get("summary", ""),
            "strengths": list(data.get("strengths", []))[:6],
            "improvement_areas": list(data.get("improvement_areas", []))[:6],
            "coaching_tips": list(data.get("coaching_tips", []))[:6],
            "delivery_alignment": data.get("delivery_alignment", ""),
        }

    # ---------------------------------------------------------- chat / voice
    COACH_SYSTEM = """You are Speechably's speech coach. You already analyzed the user's talk and now you are chatting with them.
Be warm, honest and concise (2-4 sentences unless they ask for more). Plain text, no markdown.
Reference specific moments ("around one minute in") and their own words when useful.
The analysis separates how the VOICE sounded from what the WORDS said. Moments marked incongruent are where they disagreed.
If asked about something unrelated to speaking or communication, steer back politely."""

    PRACTICE_SYSTEM = """You are a friendly conversation partner helping the user practice conversational speaking.
Keep replies short (1-3 sentences) and natural, like spoken conversation. Ask open follow-up questions.
Plain text only. Never use lists or markdown. Do not give feedback unless asked; just converse."""

    def chat(self, messages: List[Dict], context: str = "", mode: str = "coach") -> str:
        from google.genai import types
        system = self.COACH_SYSTEM if mode == "coach" else self.PRACTICE_SYSTEM
        if context:
            system += f"\n\nAnalysis of the user's talk:\n{context[:12000]}"
        # Normalise to alternating user/model turns that start with the user.
        turns: List[List] = []
        for m in messages[-20:]:
            role = "user" if m.get("role") == "user" else "model"
            text = str(m.get("content", "")).strip()[:4000]
            if not text:
                continue
            if turns and turns[-1][0] == role:
                turns[-1][1] += "\n" + text
            else:
                turns.append([role, text])
        if turns and turns[0][0] == "model":
            turns.insert(0, ["user", "(Start of conversation.)"])
        if not turns or turns[-1][0] != "user":
            raise GeminiError("The last message must come from the user.", 400, "bad_request")
        contents = [types.Content(role=r, parts=[types.Part.from_text(text=t)]) for r, t in turns]
        return self._call(contents, system=system, temperature=0.7)

    def analyze_conversation(self, transcript: List[Dict]) -> Dict:
        convo = "\n".join(f"{m.get('role', '').upper()}: {m.get('content', '')}" for m in transcript)
        user_text = " " + " ".join(m.get("content", "") for m in transcript if m.get("role") == "user").lower() + " "
        fillers = {f: len(re.findall(rf"\b{re.escape(f)}\b", user_text))
                   for f in ["um", "uh", "like", "you know", "sort of", "kind of"]}
        responses = [m.get("content", "") for m in transcript if m.get("role") == "user"]
        avg_len = sum(len(r.split()) for r in responses) / len(responses) if responses else 0
        prompt = f"""Analyze the USER's conversational skills in this practice conversation.
Focus on topic development, clarity, listening, engagement and natural flow. Be encouraging but honest.
topic_coherence and engagement_level must be one of: high, medium, low. conversational_flow_score is 0-100.

{convo}"""
        data = self._json(self._call(prompt, schema=_ConversationAnalysis, temperature=0.3))
        data["filler_word_count"] = sum(fillers.values())
        data["filler_words_breakdown"] = fillers
        data["avg_response_length_words"] = int(avg_len)
        return data


def _clip01(x, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return default


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _f(d: Optional[Dict], k: str) -> str:
    return f"{d[k]:.2f}" if d and k in d else "--"


def key_from_request(req) -> Optional[str]:
    """BYOK: the browser sends the user's key per request. Optional server key fallback."""
    key = (req.headers.get("X-Gemini-Key") or "").strip()
    if key:
        return key
    return os.environ.get("SERVER_GEMINI_API_KEY") or None


def log_safe(msg: str):
    print(msg, file=sys.stderr)
