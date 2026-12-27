"""
Utterance-level segmentation.

The old pipeline cut audio every 4-7 seconds by the clock. Those cuts landed
mid-word and mid-sentence, gave silence its own emotion label, and paired
each chunk's emotion with text from a different stretch of audio.

Here the unit of analysis is the utterance: a stretch of speech between
natural pauses, normally one sentence or clause. That is the unit both
channels can be judged on. A text model needs a complete thought, and
speech-emotion corpora such as MSP-Podcast are labelled per speaking turn,
so the acoustic model also sees inputs like the ones it was trained on.

Steps:
  1. Energy-based voice activity detection (VAD) finds speech and pauses.
  2. Gemini returns sentence-level utterances with approximate timestamps.
     Each boundary is snapped to the nearest real pause, because LLM
     timestamps drift.
  3. Very short utterances are merged into a neighbour. Long ones keep their
     text whole but are scored acoustically in pause-aligned windows of
     10 s or less (`acoustic_windows`).
  4. If transcription fails, utterances are built from VAD alone and the text
     channel is marked unavailable instead of being guessed.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

SR = 16000
FRAME = int(0.030 * SR)   # 30 ms analysis frame
HOP = int(0.010 * SR)     # 10 ms hop
# A recording with less level contrast than this (digital silence, hum, tones, white noise), or that
# never gets louder than MIN_SPEECH_DBFS, holds no speech. Across 7,514 CREMA-D and LibriSpeech clips
# the smallest contrast was 5.7 dB and the quietest loud level -44.8 dBFS (scripts/vad_study.py).
MIN_CONTRAST_DB = 3.0
MIN_SPEECH_DBFS = -60.0


@dataclass
class VadResult:
    speech: np.ndarray            # bool per frame
    frame_times: np.ndarray       # centre time of each frame (s)
    rms_db: np.ndarray            # frame energy in dBFS
    noise_floor_db: float
    threshold_db: float

    def regions(self) -> List[Tuple[float, float]]:
        return _mask_to_regions(self.speech, self.frame_times)

    def pauses(self, min_len: float = 0.25) -> List[Tuple[float, float]]:
        pauses = []
        regs = self.regions()
        for (s0, e0), (s1, _) in zip(regs, regs[1:]):
            if s1 - e0 >= min_len:
                pauses.append((e0, s1))
        return pauses

    def speech_time(self, start: float, end: float) -> float:
        sel = (self.frame_times >= start) & (self.frame_times < end)
        return float(self.speech[sel].sum()) * HOP / SR


@dataclass
class Utterance:
    start: float
    end: float
    text: str = ""
    windows: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def frame_rms_db(audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(audio) < FRAME:
        audio = np.pad(audio, (0, FRAME - len(audio)))
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    frames = audio[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    times = (np.arange(n) * HOP + FRAME / 2) / SR
    return 20 * np.log10(rms + 1e-12), times


def detect_speech(audio: np.ndarray,
                  min_speech: float = 0.12,
                  fill_gap: float = 0.20) -> VadResult:
    """Adaptive energy VAD. It holds up well on laptop and phone recordings."""
    rms_db, times = frame_rms_db(audio)
    # A low percentile finds the floor even when pauses are rare.
    noise_floor = float(np.percentile(rms_db, 3))
    loud = float(np.percentile(rms_db, 95))
    # Threshold sits 35% of the way from the noise floor to loud speech, at
    # least 6 dB above the floor and never below -55 dBFS. It is capped at
    # 12 dB under loud speech, so a recording with almost no silence still
    # counts as speech.
    threshold = max(noise_floor + 6.0, noise_floor + 0.35 * (loud - noise_floor), -55.0)
    threshold = min(threshold, loud - 12.0)
    if loud - noise_floor < MIN_CONTRAST_DB or loud < MIN_SPEECH_DBFS:
        return VadResult(np.zeros(len(rms_db), dtype=bool), times, rms_db, noise_floor, threshold)
    speech = rms_db > threshold

    # Fill short gaps (stop consonants, brief dips), then drop speech blips.
    speech = _fill_short_runs(speech, value=False, max_len=int(fill_gap * SR / HOP))
    speech = _fill_short_runs(speech, value=True, max_len=int(min_speech * SR / HOP))
    return VadResult(speech, times, rms_db, noise_floor, threshold)


def _fill_short_runs(mask: np.ndarray, value: bool, max_len: int) -> np.ndarray:
    """Flip interior runs of `value` that are shorter than max_len frames."""
    mask = mask.copy()
    n = len(mask)
    i = 0
    while i < n:
        if mask[i] == value:
            j = i
            while j < n and mask[j] == value:
                j += 1
            interior = i > 0 and j < n
            # Gaps are only filled between speech; blips are removed anywhere.
            if (j - i) < max_len and (interior or value):
                mask[i:j] = not value
            i = j
        else:
            i += 1
    return mask


def _mask_to_regions(mask: np.ndarray, times: np.ndarray) -> List[Tuple[float, float]]:
    regions = []
    half = HOP / SR / 2
    in_run = False
    start = 0.0
    for flag, t in zip(mask, times):
        if flag and not in_run:
            start, in_run = t - half, True
        elif not flag and in_run:
            regions.append((max(0.0, start), t - half))
            in_run = False
    if in_run:
        regions.append((max(0.0, start), float(times[-1]) + half))
    return regions


def _snap(t: float, pauses: List[Tuple[float, float]], tol: float) -> float:
    """Move a boundary to the middle of the nearest pause within tol seconds."""
    best, best_d = t, tol
    for p0, p1 in pauses:
        mid = (p0 + p1) / 2
        d = 0.0 if p0 <= t <= p1 else abs(mid - t)
        if d <= best_d:
            best, best_d = mid, d
    return best


def _trim_to_speech(u: Utterance, vad: VadResult) -> Utterance:
    sel = (vad.frame_times >= u.start) & (vad.frame_times < u.end) & vad.speech
    if not sel.any():
        return u
    t = vad.frame_times[sel]
    pad = 0.05
    return Utterance(max(u.start, float(t[0]) - pad), min(u.end, float(t[-1]) + pad), u.text)


def _keep_words(items: List[Utterance], ok) -> List[Utterance]:
    """Lines that fail `ok` have no usable length. Their words are kept: they join the line before, or the next one."""
    out: List[Utterance] = []
    waiting = ""
    for u in items:
        if ok(u):
            u.text, waiting = f"{waiting} {u.text}".strip(), ""
            out.append(u)
        elif out:
            out[-1].text = f"{out[-1].text} {u.text}"
        else:
            waiting = f"{waiting} {u.text}".strip()
    return out


def build_utterances(raw: Optional[List[dict]],
                     vad: VadResult,
                     duration: float,
                     snap_tol: float = 0.8,
                     min_speech: float = 1.2,
                     max_window: float = 10.0) -> Tuple[List[Utterance], bool]:
    """
    Turn transcript utterances into analysis units.

    Returns (utterances, text_available).
    """
    pauses = vad.pauses()
    items = []
    for r in raw or []:
        try:
            s, e = float(r.get("start", 0)), float(r.get("end", 0))
        except (TypeError, ValueError):
            continue
        text = str(r.get("text", "")).strip()
        s, e = max(0.0, min(s, duration)), max(0.0, min(e, duration))
        if text:
            items.append(Utterance(s, e, text))
    items.sort(key=lambda u: u.start)
    items = _keep_words(items, lambda u: u.end - u.start >= 0.05)

    if not items:
        return _utterances_from_vad(vad, duration, max_window), False

    # Snap boundaries to real pauses, then remove overlaps.
    for u in items:
        u.start = _snap(u.start, pauses, snap_tol)
        u.end = _snap(u.end, pauses, snap_tol)
    for a, b in zip(items, items[1:]):
        if b.start < a.end:
            mid = (a.end + b.start) / 2
            a.end, b.start = mid, mid
    items = [_trim_to_speech(u, vad) for u in _keep_words(items, lambda u: u.end - u.start > 0.05)]
    if not items:
        return _utterances_from_vad(vad, duration, max_window), False

    # Merge utterances with too little speech into the closer neighbour.
    merged: List[Utterance] = []
    for u in items:
        if merged and (vad.speech_time(u.start, u.end) < min_speech
                       or vad.speech_time(merged[-1].start, merged[-1].end) < min_speech):
            prev = merged[-1]
            if u.start - prev.end < 1.5:
                prev.end = max(prev.end, u.end)
                prev.text = f"{prev.text} {u.text}".strip()
                continue
        merged.append(u)

    for u in merged:
        u.windows = acoustic_windows(u.start, u.end, pauses, max_window)
    return merged, True


def acoustic_windows(start: float, end: float,
                     pauses: List[Tuple[float, float]],
                     max_window: float = 10.0) -> List[Tuple[float, float]]:
    """Split [start, end] at internal pauses so no window exceeds max_window."""
    if end - start <= max_window:
        return [(start, end)]
    inner = [((p0 + p1) / 2) for p0, p1 in pauses if start + 1.0 < (p0 + p1) / 2 < end - 1.0]
    if not inner:
        # No pause available: fall back to equal splits.
        n = int(np.ceil((end - start) / max_window))
        edges = np.linspace(start, end, n + 1)
        return [(float(a), float(b)) for a, b in zip(edges, edges[1:])]
    target = (start + end) / 2
    cut = min(inner, key=lambda m: abs(m - target))
    return (acoustic_windows(start, cut, pauses, max_window)
            + acoustic_windows(cut, end, pauses, max_window))


def _utterances_from_vad(vad: VadResult, duration: float,
                         max_window: float) -> List[Utterance]:
    """Fallback with no transcript: group speech regions split by pauses of 0.6 s or more."""
    regions = vad.regions()
    if not regions:
        return []
    groups = [[regions[0]]]
    for r in regions[1:]:
        cur = groups[-1]
        if r[0] - cur[-1][1] < 0.6 and (r[1] - cur[0][0]) <= max_window:
            cur.append(r)
        else:
            groups.append([r])
    out = []
    pauses = vad.pauses()
    for g in groups:
        s, e = g[0][0], g[-1][1]
        if e - s < 0.4:
            continue
        u = Utterance(s, min(e, duration), "")
        u.windows = acoustic_windows(u.start, u.end, pauses, max_window)
        out.append(u)
    return out
