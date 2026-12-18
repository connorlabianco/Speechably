"""
Local transcription with faster-whisper (the keyless replacement for
GeminiService.transcribe).

The model is loaded on first use, not at import: WHISPER_MODEL (default
"base.en"), int8 on CPU. transcribe() returns the same structure as
GeminiService.transcribe,

    {"language": "en", "utterances": [{"start": s, "end": s, "text": str}, ...]}

Whisper segments can be long. When a segment runs past MAX_UTTERANCE_S it is
split at sentence punctuation using word timestamps, so utterances stay
roughly one sentence each, like the Gemini prompt asks for.
"""
import os
import sys
import threading
from typing import Dict, List, Optional, Union

import numpy as np

DEFAULT_MODEL = "base.en"
MAX_UTTERANCE_S = 10.0
MIN_PIECE_S = 1.0
SENTENCE_END = (".", "?", "!", "…")
# Whisper tends to clean up fillers. A prompt that contains some nudges it to keep them.
FILLER_PROMPT = "Um, so, uh, I was like, you know, thinking about it. Hmm, okay."


def split_segment(seg_start: float, seg_end: float, text: str, words: Optional[List[Dict]],
                  max_len: float = MAX_UTTERANCE_S, min_piece: float = MIN_PIECE_S) -> List[Dict]:
    """Split one segment at sentence punctuation. words: [{word,start,end}]."""
    text = (text or "").strip()
    if not text:
        return []
    whole = [{"start": round(seg_start, 2), "end": round(seg_end, 2), "text": text}]
    if not words or seg_end - seg_start <= max_len:
        return whole
    pieces, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        token = (w["word"] or "").strip()
        last = i == len(words) - 1
        if last or (token.endswith(SENTENCE_END) and w["end"] - cur[0]["start"] >= min_piece
                    and words[-1]["end"] - w["end"] >= min_piece):
            pieces.append(cur)
            cur = []
    if len(pieces) <= 1:
        return whole
    return [{"start": round(p[0]["start"], 2), "end": round(p[-1]["end"], 2),
             "text": "".join(w["word"] for w in p).strip()} for p in pieces
            if "".join(w["word"] for w in p).strip()]


class LocalTranscriber:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.environ.get("WHISPER_MODEL", DEFAULT_MODEL)
        self.compute_type = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
        self._lock = threading.Lock()       # guards loading
        self._run_lock = threading.Lock()   # one transcription at a time on the shared CPU model
        self._model = None
        self.error: Optional[str] = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(
                    self.model_name, device="cpu", compute_type=self.compute_type,
                    cpu_threads=max(1, int(os.environ.get("WHISPER_THREADS", "4"))))
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
                print(f"Whisper failed to load: {self.error}", file=sys.stderr)
                raise
            print(f"Whisper ready: {self.model_name} ({self.compute_type})", file=sys.stderr)
            return self._model

    def transcribe(self, audio: Union[str, np.ndarray], duration: Optional[float] = None) -> Dict:
        """audio: path to an audio file, or a mono float32 array at 16 kHz."""
        model = self.load()
        english_only = self.model_name.endswith(".en")
        with self._run_lock:
            segments, info = model.transcribe(
                audio, language="en" if english_only else None, word_timestamps=True,
                beam_size=1, condition_on_previous_text=False,
                initial_prompt=os.environ.get("WHISPER_PROMPT", FILLER_PROMPT),
                vad_filter=False)
            utts: List[Dict] = []
            for seg in segments:   # generator: decoding happens here, inside the lock
                words = [{"word": w.word, "start": float(w.start), "end": float(w.end)}
                         for w in (getattr(seg, "words", None) or [])]
                utts.extend(split_segment(float(seg.start), float(seg.end), seg.text, words))
        if duration:
            for u in utts:
                u["end"] = round(min(u["end"], duration), 2)
                u["start"] = round(min(u["start"], u["end"]), 2)
        return {"language": getattr(info, "language", "") or ("en" if english_only else ""),
                "utterances": utts}


_instance: Optional[LocalTranscriber] = None
_instance_lock = threading.Lock()


def get_local_transcriber() -> LocalTranscriber:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = LocalTranscriber()
        return _instance
