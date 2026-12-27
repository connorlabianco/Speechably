"""
Voice-vs-words fusion and disagreement detection.

Two channels are scored separately and compared:
  * voice: an audio-only model (WavLM, MSP-Podcast) -> arousal/dominance/valence
  * words: a text-only rater (Gemini or the local text model) that never hears
    the audio -> the same three dimensions on 0-1

Keeping the channels apart matters. Audio-language models lean on the words
and miss tone when the two conflict, so one model hearing both would hide
the very lines this module looks for.

How disagreement is measured
----------------------------
Shipped default (method="polarity", chosen on the calibration split, see
docs/BENCHMARKS.md): each channel gets a calibrated probability of being
positive, p_v and p_w, from logistic regressions fitted on held-out data, and

    p_incongruent = p_v (1 - p_w) + (1 - p_v) p_w      (the polarities differ)

scaled by voice reliability. On 64 unseen CREMA-D speakers paired with EmoBank
text this scores higher than the distance method, but the words alone do well on that test too
(docs/BENCHMARKS.md, section 5). The residual model below
still types each conflict (which direction the voice departs), and on real
sitcom sarcasm (MUStARD) its non-directional score is the one that carries
signal (0.665 vs 0.50), because sarcastic lines there sound *more* upbeat.

The "residual" method:
The "distance" method, called v1 in this file, follows Jing & Laban (2026). It
put both channels on a 0-1 scale, took the Euclidean
distance between them, and turned it into a probability with a hand-set
two-component Gaussian mixture. That has three problems:

1. The two channels are different raters on different scales. A fixed
   offset between them (the voice model rarely outputs high valence, say)
   looks like disagreement on every utterance.
2. It ignores how noisy each dimension is. Valence from audio alone is the
   weakest dimension in speech emotion recognition, so a voice-words gap in
   valence is much weaker evidence than the same gap in arousal.
3. Its "probability" was never fitted to anything labelled.

The residual method asks a better question: *given these words, how
unusual is this voice?*

    expected_voice = intercept + coef @ (words - 0.5)        (per dimension)
    z_d            = (voice_d - expected_voice_d) / resid_sd_d
    score          = sqrt( sum_d  w_d * (z_d * sqrt(r_v))^2 )
    p_incongruent  = sigmoid(platt_a + platt_b * score)

`intercept`, `coef` and `resid_sd` are fitted on congruent speech, so the
offset between raters is absorbed into the intercept, and each dimension's
noise (acoustic-model error plus normal variation) sets its own scale.
`w_d` and the Platt pair are fitted on labelled pairs (logistic regression),
so p_incongruent is a calibrated probability. Voice reliability r_v shrinks z
toward 0 for short, quiet or clipped audio (it inflates the noise variance by
1/r_v). The signed z values also say which way the voice departs, which is
what the conflict types below use.

Lexically neutral words are handled separately. A sentence like "the next
slide shows Q3 revenue" predicts a neutral voice. An expressive voice there is
the voice *adding* information, not contradicting the words, so it gets the
status "voice_adds" (not a conflict), except tense delivery (high arousal,
low valence on calm content), which is the classic sign of nerves and is
reported as `tense_delivery`. (v1 gated neutral text out entirely, so its own
`tense_delivery` type could almost never fire.)

The v1 method is kept as `method="distance"` for comparison; the benchmark in
training/bench_incongruence.py scores both on held-out speakers.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

DIMS = ("valence", "arousal", "dominance")


def _eye3():
    return [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]


@dataclass
class FusionConfig:
    method: str = "residual"        # "polarity" or "residual" (v2), "distance" (v1, kept for ablation)

    # ---- acoustic calibration (raw model output -> 0-1 scale, 0.5 = population mean)
    acoustic_mean: Dict[str, float] = field(default_factory=lambda: {
        "valence": 0.45, "arousal": 0.45, "dominance": 0.47})
    acoustic_std: Dict[str, float] = field(default_factory=lambda: {
        "valence": 0.10, "arousal": 0.13, "dominance": 0.11})
    spread: float = 0.18            # calibrated = 0.5 + spread * z

    # ---- residual model (v2). Expected *calibrated* voice given the words.
    # Defaults: the voice follows the words weakly; fit with
    # training/bench_incongruence.py or training/calibrate_fusion.py.
    resid_intercept: Dict[str, float] = field(default_factory=lambda: {
        "valence": 0.5, "arousal": 0.5, "dominance": 0.5})
    resid_coef: List[List[float]] = field(default_factory=lambda: [
        [0.45, 0.0, 0.0],           # rows: voice dims (V, A, D); cols: words dims (V, A, D)
        [0.0, 0.45, 0.0],
        [0.0, 0.0, 0.35]])
    resid_sd: Dict[str, float] = field(default_factory=lambda: {
        "valence": 0.17, "arousal": 0.16, "dominance": 0.16})
    z_weights: Dict[str, float] = field(default_factory=lambda: {
        "valence": 1.0, "arousal": 0.5, "dominance": 0.25})
    platt_a: float = -4.0           # p = sigmoid(a + b * score)
    platt_b: float = 2.0
    neutral_text_intensity: float = 0.25   # below this, the words count as lexically neutral

    # ---- polarity model (v2, method="polarity"): calibrated P(positive) per channel,
    # p_incongruent = P(the two polarities differ). Logistic regressions fitted on held-out
    # calibration data by training/bench_incongruence.py. Voice input: raw model output.
    # Words input: z = (words - 0.5) / 0.18.
    polarity_voice: Dict = field(default_factory=lambda: {
        "intercept": 0.0, "coef": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0}})
    polarity_words: Dict = field(default_factory=lambda: {
        "intercept": 0.0, "coef": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0}})

    # ---- v1 distance + 2-component GMM (method="distance")
    dist_weights: Dict[str, float] = field(default_factory=lambda: {
        "valence": 1.0, "arousal": 1.0, "dominance": 0.5})
    gmm_congruent: tuple = (0.12, 0.07)   # (mean, std)
    gmm_incongruent: tuple = (0.36, 0.12)
    prior_incongruent: float = 0.25

    p_threshold: float = 0.5        # p_incon above this -> candidate conflict
    min_reliability: float = 0.35   # channels must reach this to claim a conflict

    # ---- fusion into "perceived"
    trust_voice: Dict[str, float] = field(default_factory=lambda: {
        "valence": 0.6, "arousal": 1.0, "dominance": 0.8})
    trust_words: Dict[str, float] = field(default_factory=lambda: {
        "valence": 1.0, "arousal": 0.45, "dominance": 0.6})
    prosody_boost_on_conflict: float = 1.5

    smoothing_tau: float = 3.0      # seconds, light smoothing of the voice track

    @classmethod
    def from_dict(cls, d: Dict) -> "FusionConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("gmm_congruent", "gmm_incongruent"):
            if k in known:
                known[k] = tuple(known[k])
        return cls(**known)


# ------------------------------------------------------------------ helpers
def _gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def _sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-x)))


def p_incongruent(distance: float, cfg: FusionConfig) -> float:
    """v1: posterior of the 'incongruent' GMM component for a voice-words distance."""
    pi = cfg.prior_incongruent
    a = (1 - pi) * _gauss(distance, *cfg.gmm_congruent)
    b = pi * _gauss(distance, *cfg.gmm_incongruent)
    if distance > cfg.gmm_incongruent[0]:      # beyond the incongruent mean, stay at the max
        return float(max(b / (a + b + 1e-12), p_incongruent(cfg.gmm_incongruent[0], cfg)))
    return float(b / (a + b + 1e-12))


def v1_distance(voice: Dict[str, float], words: Dict[str, float], cfg: FusionConfig) -> float:
    wsum = sum(cfg.dist_weights.values())
    return float(np.sqrt(sum(cfg.dist_weights[d] * (voice[d] - words[d]) ** 2 for d in DIMS) / wsum))


def effective_words(words: Dict[str, float], n_words: int, confidence: float) -> np.ndarray:
    """Shrink the words toward neutral when there are few of them or the rater is unsure."""
    w = np.array([words[d] for d in DIMS], float)
    shrink = min(1.0, max(n_words, 0) / 6.0) * float(np.clip(confidence, 0, 1))
    return 0.5 + shrink * (w - 0.5)


def residual_z(voice: Dict[str, float], words_eff: np.ndarray, cfg: FusionConfig) -> np.ndarray:
    """Signed residual of the calibrated voice against what these words predict, in SD units."""
    v = np.array([voice[d] for d in DIMS], float)
    expected = np.array([cfg.resid_intercept[d] for d in DIMS]) + \
        np.asarray(cfg.resid_coef, float) @ (words_eff - 0.5)
    sd = np.array([max(cfg.resid_sd[d], 1e-3) for d in DIMS])
    return (v - expected) / sd


def residual_score(z: np.ndarray, r_v: float, cfg: FusionConfig) -> float:
    w = np.array([cfg.z_weights[d] for d in DIMS])
    zr = z * np.sqrt(max(r_v, 0.0))                # noise variance inflated by 1/r_v
    return float(np.sqrt(np.sum(w * zr ** 2)))


def residual_p(score: float, cfg: FusionConfig) -> float:
    return _sigmoid(cfg.platt_a + cfg.platt_b * score)


def polarity_p(raw_voice: Dict[str, float], words: Dict[str, float], cfg: FusionConfig) -> float:
    """P(voice and words have opposite polarity) = p_v (1 - p_w) + (1 - p_v) p_w."""
    pv = _sigmoid(cfg.polarity_voice["intercept"] +
                  sum(cfg.polarity_voice["coef"][d] * raw_voice[d] for d in DIMS))
    pw = _sigmoid(cfg.polarity_words["intercept"] +
                  sum(cfg.polarity_words["coef"][d] * (words[d] - 0.5) / 0.18 for d in DIMS))
    return float(pv * (1 - pw) + (1 - pv) * pw)


def calibrate_voice(raw: Dict[str, float], cfg: FusionConfig) -> Dict[str, float]:
    out = {}
    for d in DIMS:
        z = (raw[d] - cfg.acoustic_mean[d]) / cfg.acoustic_std[d]
        out[d] = float(np.clip(0.5 + cfg.spread * z, 0.0, 1.0))
    return out


def voice_reliability(prosody: Dict, duration: float) -> float:
    dur = np.clip((duration - 0.8) / 1.7, 0.15, 1.0)               # full at >= 2.5 s
    speech = np.clip(prosody.get("speech_ratio", 1.0) / 0.5, 0.2, 1.0)
    snr = np.clip((prosody.get("snr_db", 30.0) - 6.0) / 14.0, 0.2, 1.0)  # full at >= 20 dB
    clip = 1.0 - np.clip(prosody.get("clipping", 0.0) * 50, 0.0, 0.7)
    return float(np.clip(dur * speech * snr * clip, 0.05, 1.0))


def words_reliability(n_words: int, confidence: float, lexical_intensity: float) -> float:
    """v1 reliability: lexically neutral text counts as weak evidence."""
    if n_words == 0:
        return 0.0
    length = min(1.0, n_words / 6.0)
    transparency = 0.2 + 0.8 * float(np.clip(lexical_intensity, 0, 1))
    return float(np.clip(length * np.clip(confidence, 0, 1) * transparency, 0.0, 1.0))


def lexical_intensity_of(words: Dict[str, float]) -> float:
    """Fallback when the rater gives none: how far the words sit from neutral (0-1)."""
    return float(np.clip(2 * max(abs(words["valence"] - 0.5), abs(words["arousal"] - 0.5)), 0, 1))


def smooth_track(times: np.ndarray, values: np.ndarray, weights: np.ndarray, tau: float) -> np.ndarray:
    if len(values) < 3 or tau <= 0:
        return values
    out = np.empty_like(values)
    for i, t in enumerate(times):
        k = np.exp(-np.abs(times - t) / tau) * weights
        k[i] *= 2.0                                   # stay close to the utterance itself
        out[i] = (k[:, None] * values).sum(0) / k.sum()
    return out


def delivery_label(v: Dict[str, float]) -> str:
    """Map fused VAD to a coaching-friendly label."""
    a, val = v["arousal"], v["valence"]
    hi, lo = 0.58, 0.42
    if a >= hi and val >= hi:
        return "energized"
    if a >= hi and val <= lo:
        return "tense"
    if a <= lo and val >= hi:
        return "calm"
    if a <= lo and val <= lo:
        return "flat"
    if a <= lo:
        return "subdued"
    if a >= hi:
        return "animated"
    return "steady"


def assurance_label(dominance: float) -> str:
    if dominance >= 0.58:
        return "assured"
    if dominance <= 0.40:
        return "hesitant"
    return "neutral"


CONFLICT_TEXT = {
    "flat_delivery": "Your words are upbeat or exciting, but your voice sounds low-energy here. "
                     "Listeners will believe the voice. Lift your pitch and pace on the key phrase.",
    "sounds_unsure": "The wording is confident, but the voice sounds unsure (falling energy, "
                     "low assurance). Finish the sentence strongly and avoid trailing off.",
    "tense_delivery": "Neutral or calm content, but your voice sounds tense. This is often nerves. "
                      "Slow down and breathe before the next sentence.",
    "possible_sarcasm": "Positive words in a negative-sounding tone. This can come across as "
                        "sarcastic or unconvinced, even if you didn't mean it.",
    "upbeat_on_serious": "Serious or negative content delivered in an upbeat tone. This can undercut "
                         "the message (or be nervous smiling). Match your tone to the point.",
    "mismatch": "Your tone and your words point in different directions here.",
}


def classify_conflict(voice: Dict[str, float], words: Dict[str, float],
                      sarcasm_hint: bool) -> str:
    """v1 typing from raw differences (used by method="distance")."""
    dv = voice["valence"] - words["valence"]
    da = voice["arousal"] - words["arousal"]
    dd = voice["dominance"] - words["dominance"]
    candidates = []
    if words["valence"] >= 0.6 and dv <= -0.2:
        candidates.append(("possible_sarcasm", -dv + (0.15 if sarcasm_hint else 0)))
    if (words["arousal"] >= 0.55 or words["valence"] >= 0.62) and da <= -0.15:
        candidates.append(("flat_delivery", -da))
    if words["dominance"] >= 0.55 and dd <= -0.15:
        candidates.append(("sounds_unsure", -dd * 0.9))
    if words["arousal"] <= 0.55 and da >= 0.2 and voice["valence"] <= 0.5:
        candidates.append(("tense_delivery", da))
    if words["valence"] <= 0.4 and dv >= 0.2:
        candidates.append(("upbeat_on_serious", dv))
    if not candidates:
        return "mismatch"
    return max(candidates, key=lambda c: c[1])[0]


def classify_residual(z: np.ndarray, words: Dict[str, float], sarcasm_hint: bool) -> str:
    """v2 typing from signed residuals (z: valence, arousal, dominance)."""
    zv, za, zd = (float(x) for x in z)
    candidates = []
    if words["valence"] >= 0.58 and zv <= -1.0:
        candidates.append(("possible_sarcasm", -zv + (0.5 if sarcasm_hint else 0)))
    if words["valence"] <= 0.42 and zv >= 1.0:
        candidates.append(("upbeat_on_serious", zv))
    if (words["arousal"] >= 0.55 or words["valence"] >= 0.6) and za <= -1.0:
        candidates.append(("flat_delivery", -za))
    if words["dominance"] >= 0.55 and zd <= -1.0:
        candidates.append(("sounds_unsure", -zd * 0.9))
    if words["arousal"] <= 0.55 and za >= 1.0 and zv <= 0:
        candidates.append(("tense_delivery", za))
    if not candidates:
        return "mismatch"
    return max(candidates, key=lambda c: c[1])[0]


# ------------------------------------------------------------------ main
def fuse_utterances(utts: List[Dict], cfg: Optional[FusionConfig] = None) -> List[Dict]:
    """
    utts: one dict per utterance, with keys
      start, end, n_words,
      voice_raw: {valence, arousal, dominance} | {} (raw acoustic model output)
      words: {valence, arousal, dominance, confidence, lexical_intensity, sarcasm_possible, emotion} | None
      prosody: dict from services.prosody
    Returns the same dicts enriched with voice/words/perceived/status/conflict fields.
    """
    cfg = cfg or FusionConfig()
    if not utts:
        return []

    # 1) Calibrate and lightly smooth the voice track.
    has_voice = np.array([bool(u.get("voice_raw")) for u in utts])
    times = np.array([(u["start"] + u["end"]) / 2 for u in utts])
    v_rel = np.array([voice_reliability(u.get("prosody", {}), u["end"] - u["start"])
                      if hv else 0.0 for u, hv in zip(utts, has_voice)])
    v_cal = np.array([[calibrate_voice(u["voice_raw"], cfg)[d] for d in DIMS] if hv
                      else [0.5, 0.5, 0.5] for u, hv in zip(utts, has_voice)])
    if has_voice.sum() >= 3:
        idx = np.where(has_voice)[0]
        v_cal[idx] = smooth_track(times[idx], v_cal[idx], np.maximum(v_rel[idx], 0.05),
                                  cfg.smoothing_tau)

    out = []
    for i, u in enumerate(utts):
        voice = {d: round(float(v_cal[i][k]), 3) for k, d in enumerate(DIMS)} if has_voice[i] else None
        w = u.get("words") or None
        words = {d: round(float(np.clip(w.get(d, 0.5), 0, 1)), 3) for d in DIMS} if w else None
        r_v = float(v_rel[i])
        conf = float((w or {}).get("confidence", 0.7))
        lex = (w or {}).get("lexical_intensity")
        lex = float(lex) if lex is not None else (lexical_intensity_of(words) if words else 0.0)
        r_w = words_reliability(u.get("n_words", 0), conf, lex) if w else 0.0
        sarcasm_hint = bool((w or {}).get("sarcasm_possible"))

        # 2) Incongruence.
        distance, p_inc, z, score, p_full = None, None, None, None, None
        if voice and words:
            distance = v1_distance(voice, words, cfg)
            if cfg.method == "distance":
                p_inc = p_incongruent(distance, cfg)
            else:
                z = residual_z(voice, effective_words(words, u.get("n_words", 0), conf), cfg)
                score = residual_score(z, r_v, cfg)
                if cfg.method == "polarity":
                    # Reliability shrinks the contradiction probability toward "can't tell" (its prior).
                    p_full = polarity_p(u["voice_raw"], words, cfg)
                    p_inc = float(r_v * p_full)
                else:
                    p_inc = residual_p(score, cfg)
                    p_full = residual_p(residual_score(z, 1.0, cfg), cfg)   # as if the audio were clean

        ctype = None
        if p_inc is None:
            status = "single_channel"
        elif p_inc < cfg.p_threshold:
            # Would this be a mismatch on clean audio? Then say "possible", not "matched".
            weak = r_v < cfg.min_reliability or u.get("n_words", 0) < 3
            status = "uncertain" if (p_full is not None and weak and p_full >= cfg.p_threshold) else "congruent"
        elif cfg.method == "distance":
            status = "uncertain" if min(r_v, r_w) < cfg.min_reliability else "incongruent"
            if status == "incongruent":
                ctype = classify_conflict(voice, words, sarcasm_hint)
        elif r_v < cfg.min_reliability or u.get("n_words", 0) < 3:
            status = "uncertain"   # looks like a mismatch, but the evidence is too thin
        elif lex < cfg.neutral_text_intensity:
            # Neutral words: an expressive voice adds information. Only nerves count as a conflict.
            if z[1] >= 1.0 and z[0] <= 0:
                status, ctype = "incongruent", "tense_delivery"
            else:
                status = "voice_adds"
        else:
            status = "incongruent"
            ctype = classify_residual(z, words, sarcasm_hint)

        # 3) Reliability- and dimension-aware fusion into "perceived".
        perceived = {}
        for d in DIMS:
            wv = r_v * cfg.trust_voice[d] * (cfg.prosody_boost_on_conflict if status == "incongruent" else 1.0)
            ww = r_w * cfg.trust_words[d]
            if voice is None and words is None:
                perceived[d] = 0.5
            elif wv + ww < 1e-6:
                perceived[d] = (voice or words)[d]
            else:
                perceived[d] = ((voice[d] if voice else 0) * wv + (words[d] if words else 0) * ww) / (wv + ww)
            perceived[d] = round(float(perceived[d]), 3)

        conflict = None
        if status == "incongruent":
            conflict = {
                "type": ctype,
                "message": CONFLICT_TEXT[ctype],
                "strength": round(float(p_inc * np.sqrt(max(r_v, 0) * max(r_w, 0.2))), 3),
            }

        label = delivery_label(perceived) if (voice or words) else "unknown"
        enriched = dict(u)
        enriched.update({
            "voice": voice,
            "words": words,
            "perceived": perceived,
            "voice_reliability": round(r_v, 3),
            "words_reliability": round(r_w, 3),
            "distance": None if distance is None else round(distance, 3),
            "residual_z": None if z is None else {d: round(float(z[k]), 2) for k, d in enumerate(DIMS)},
            "incongruence_score": None if score is None else round(score, 3),
            "p_incongruent": None if p_inc is None else round(p_inc, 3),
            "status": status,
            "conflict": conflict,
            "label": label,
            "assurance": assurance_label(perceived["dominance"]),
        })
        out.append(enriched)
    return out


def summarize(fused: List[Dict], total_duration: float) -> Dict:
    if not fused:
        return {"utterances": 0}
    durs = np.array([u["end"] - u["start"] for u in fused])
    w = durs / max(durs.sum(), 1e-6)

    def wmean(key):
        rows = [(u[key], wi) for u, wi in zip(fused, w) if u.get(key)]
        if not rows:
            return None
        tot = sum(wi for _, wi in rows)
        return {d: round(float(sum(r[d] * wi for r, wi in rows) / tot), 3) for d in DIMS}

    label_time: Dict[str, float] = {}
    for u, d in zip(fused, durs):
        label_time[u["label"]] = label_time.get(u["label"], 0.0) + float(d)
    statuses = {}
    for u, d in zip(fused, durs):
        statuses[u["status"]] = statuses.get(u["status"], 0.0) + float(d)

    voiced = [u for u in fused if u.get("voice")]
    arousal_var = float(np.std([u["voice"]["arousal"] for u in voiced])) if len(voiced) > 2 else 0.0
    pitch = [u["prosody"].get("pitch_range_semitones", 0) for u in fused if u.get("prosody")]

    conflicts = sorted([u for u in fused if u["conflict"]],
                       key=lambda u: u["conflict"]["strength"] * (u["end"] - u["start"]), reverse=True)
    analysed = max(sum(statuses.get(s, 0) for s in ("congruent", "incongruent", "uncertain", "voice_adds")),
                   1e-6)
    return {
        "utterances": len(fused),
        "voice_mean": wmean("voice"),
        "words_mean": wmean("words"),
        "perceived_mean": wmean("perceived"),
        "label_seconds": {k: round(v, 1) for k, v in label_time.items()},
        "status_seconds": {k: round(v, 1) for k, v in statuses.items()},
        "incongruent_share": round(statuses.get("incongruent", 0.0) / analysed, 3),
        "voice_adds_share": round(statuses.get("voice_adds", 0.0) / analysed, 3),
        "voice_energy_variation": round(arousal_var, 3),
        "median_pitch_range_semitones": round(float(np.median(pitch)), 2) if pitch else 0.0,
        "top_conflicts": [
            {"start": round(u["start"], 2), "end": round(u["end"], 2), "text": u.get("text", ""),
             "type": u["conflict"]["type"], "message": u["conflict"]["message"],
             "strength": u["conflict"]["strength"]}
            for u in conflicts[:5]
        ],
    }
