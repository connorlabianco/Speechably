"""
Audio extraction and loading.

Replaces the old AudioSegmenter, which cut every upload into fixed 4-7 s
chunks by the clock. Chunking now happens later, along utterance boundaries
(see services/segmentation.py), so this module only:

  1. extracts a 16 kHz mono PCM WAV for the acoustic model and prosody, and
  2. makes a small mono MP3 copy that is sent to Gemini for transcription.
"""
import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000


class AudioError(RuntimeError):
    """Raised when ffmpeg cannot read or convert the upload (reported to the user as a 400)."""
    status = 400
    code = "audio_error"


@dataclass
class ExtractedAudio:
    wav_path: str
    mp3_path: str
    duration: float


class AudioService:
    def __init__(self, ffmpeg_path: Optional[str] = None):
        self.ffmpeg = ffmpeg_path or os.environ.get("FFMPEG_PATH", "ffmpeg")
        if not (shutil.which(self.ffmpeg) or os.path.isfile(self.ffmpeg)):
            raise AudioError(
                f"FFmpeg not found ('{self.ffmpeg}'). Install it or set FFMPEG_PATH."
            )

    def _run(self, args):
        result = subprocess.run(
            [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            raise AudioError(f"FFmpeg failed: {result.stderr.strip()[:500]}")

    def extract(self, input_path: str, out_dir: str) -> ExtractedAudio:
        os.makedirs(out_dir, exist_ok=True)
        wav_path = os.path.join(out_dir, "audio_16k.wav")
        mp3_path = os.path.join(out_dir, "audio_for_gemini.mp3")

        # 16 kHz mono 16-bit PCM for the models.
        self._run(["-i", input_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                   "-acodec", "pcm_s16le", wav_path])
        # Small copy for Gemini: 10 minutes of audio is about 2.4 MB, well under
        # the inline request limit, so no Files API upload is needed.
        self._run(["-i", wav_path, "-ac", "1", "-ar", str(SAMPLE_RATE),
                   "-codec:a", "libmp3lame", "-b:a", "32k", mp3_path])

        duration = wav_duration(wav_path)
        if duration <= 0.2:
            raise AudioError("The upload has no usable audio track.")
        return ExtractedAudio(wav_path=wav_path, mp3_path=mp3_path, duration=duration)


def wav_duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def load_wav(path: str) -> np.ndarray:
    """Load a 16-bit PCM mono WAV as float32 in [-1, 1]."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise AudioError("Expected 16-bit PCM audio")
        if w.getframerate() != SAMPLE_RATE:
            raise AudioError(f"Expected {SAMPLE_RATE} Hz audio, got {w.getframerate()}")
        frames = w.readframes(w.getnframes())
        channels = w.getnchannels()
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio
