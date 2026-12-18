"""
Interpretable prosody features per utterance (numpy only).

These do not replace the learned acoustic model. They let the coach explain
its findings in plain terms ("your pitch barely moved", "long pauses") and
let the fusion step judge how reliable the acoustic channel is: very quiet,
clipped or mostly silent audio gets less weight.
"""
from typing import Dict

import numpy as np

from services.segmentation import VadResult, SR


def _f0_autocorr(frame: np.ndarray, fmin: float = 60.0, fmax: float = 400.0) -> float:
    frame = frame - frame.mean()
    energy = np.dot(frame, frame)
    if energy < 1e-6:
        return 0.0
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    lo, hi = int(SR / fmax), int(SR / fmin)
    if hi >= len(corr):
        return 0.0
    lag = lo + int(np.argmax(corr[lo:hi]))
    # Voicing check: the normalised peak must be clearly periodic.
    if corr[lag] / energy < 0.35:
        return 0.0
    return SR / lag


def utterance_prosody(audio: np.ndarray, vad: VadResult, start: float, end: float) -> Dict:
    s, e = int(start * SR), int(end * SR)
    seg = audio[s:e]
    dur = max(1e-3, end - start)
    speech_time = vad.speech_time(start, end)

    sel = (vad.frame_times >= start) & (vad.frame_times < end)
    db = vad.rms_db[sel & vad.speech] if sel.any() else np.array([])
    rms_db = float(np.median(db)) if db.size else -90.0
    clipping = float(np.mean(np.abs(seg) > 0.98)) if seg.size else 0.0

    # Pitch on voiced 40 ms frames, every 20 ms, max ~150 frames per utterance.
    f0s = []
    win, hop = int(0.040 * SR), int(0.020 * SR)
    step = max(hop, (len(seg) - win) // 150) if len(seg) > win else hop
    for i in range(0, max(0, len(seg) - win), step):
        f0 = _f0_autocorr(seg[i:i + win])
        if f0 > 0:
            f0s.append(f0)
    f0s = np.array(f0s)
    if f0s.size >= 5:
        semis = 12 * np.log2(f0s / np.median(f0s))
        f0_median = float(np.median(f0s))
        f0_range_st = float(np.percentile(semis, 90) - np.percentile(semis, 10))
    else:
        f0_median, f0_range_st = 0.0, 0.0

    snr_db = rms_db - vad.noise_floor_db
    return {
        "speech_ratio": round(speech_time / dur, 3),
        "speech_time": round(speech_time, 3),
        "rms_db": round(rms_db, 1),
        "snr_db": round(snr_db, 1),
        "clipping": round(clipping, 4),
        "f0_median_hz": round(f0_median, 1),
        "pitch_range_semitones": round(f0_range_st, 2),
    }
