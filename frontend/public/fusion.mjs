// Port of backend/services/fusion.py (fuse_utterances, polarity method) with the shipped
// calibration (public/calibration.json = backend/fusion_config.json). Checked against
// fixtures/expected/fusion.json by fusion.test.mjs; keep the two implementations in step.
const DIMS = ["valence", "arousal", "dominance"];
const clip = (x, l = 0, h = 1) => Math.min(h, Math.max(l, x));
const round = (x, d = 3) => Math.round(x * 10 ** d) / 10 ** d;
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const wordCount = (t) => (String(t || "").trim() ? String(t).trim().split(/\s+/).length : 0);

// Short coaching lines shown in the review, one per conflict type.
export const CONFLICT_MESSAGES = {
  possible_sarcasm: "Your words sound positive, but the delivery may sound skeptical. Stress the positive phrase.",
  upbeat_on_serious: "Slow down and let the serious point land.",
  flat_delivery: "Lift your pitch on the word that matters most.",
  sounds_unsure: "Keep your volume steady through the last word.",
  tense_delivery: "Take a breath before this line to ease the tension.",
  mismatch: "Try matching the emphasis to the meaning of this sentence.",
};

export function voiceReliability(p = {}, duration) {
  const dur = clip((duration - 0.8) / 1.7, 0.15, 1);
  const speech = clip((p.speech_ratio ?? 1) / 0.5, 0.2, 1);
  const snr = clip(((p.snr_db ?? 30) - 6) / 14, 0.2, 1);
  const cl = 1 - clip((p.clipping ?? 0) * 50, 0, 0.7);
  return clip(dur * speech * snr * cl, 0.05, 1);
}

export function wordsReliability(nWords, confidence, lex) {
  if (nWords === 0) return 0;
  return clip(Math.min(1, nWords / 6) * clip(confidence) * (0.2 + 0.8 * clip(lex)));
}

const calibrate = (raw, c) =>
  DIMS.map((d) => clip(0.5 + (c.spread * (raw[d] - c.acoustic_mean[d])) / c.acoustic_std[d]));

export function polarity(rawVoice, words, c) {
  const pv = sigmoid(c.polarity_voice.intercept + DIMS.reduce((s, d) => s + c.polarity_voice.coef[d] * rawVoice[d], 0));
  const pw = sigmoid(
    c.polarity_words.intercept + DIMS.reduce((s, d) => s + (c.polarity_words.coef[d] * (words[d] - 0.5)) / 0.18, 0),
  );
  return { pv, pw, p: pv * (1 - pw) + (1 - pv) * pw };
}

function residualZ(voice, words, nWords, confidence, c) {
  const shrink = Math.min(1, Math.max(nWords, 0) / 6) * clip(confidence);
  const eff = DIMS.map((d) => shrink * (words[d] - 0.5)); // effective_words - 0.5
  return DIMS.map((d, j) => {
    const expected = c.resid_intercept[d] + eff.reduce((s, x, m) => s + c.resid_coef[j][m] * x, 0);
    return (voice[d] - expected) / Math.max(c.resid_sd[d], 1e-3);
  });
}

function classifyResidual([zv, za, zd], w) {
  const cands = [];
  if (w.valence >= 0.58 && zv <= -1) cands.push(["possible_sarcasm", -zv]);
  if (w.valence <= 0.42 && zv >= 1) cands.push(["upbeat_on_serious", zv]);
  if ((w.arousal >= 0.55 || w.valence >= 0.6) && za <= -1) cands.push(["flat_delivery", -za]);
  if (w.dominance >= 0.55 && zd <= -1) cands.push(["sounds_unsure", -zd * 0.9]);
  if (w.arousal <= 0.55 && za >= 1 && zv <= 0) cands.push(["tense_delivery", za]);
  if (!cands.length) return "mismatch";
  return cands.reduce((a, b) => (b[1] > a[1] ? b : a))[0]; // first maximum, as Python's max()
}

function smooth(times, values, weights, tau) {
  return values.map((_, i) => {
    const k = times.map((t, j) => Math.exp(-Math.abs(t - times[i]) / tau) * weights[j] * (i === j ? 2 : 1));
    const s = k.reduce((a, b) => a + b, 0);
    return DIMS.map((_, m) => values.reduce((a, v, j) => a + k[j] * v[m], 0) / s);
  });
}

function deliveryLabel(v) {
  const a = v.arousal,
    val = v.valence;
  if (a >= 0.58 && val >= 0.58) return "energized";
  if (a >= 0.58 && val <= 0.42) return "tense";
  if (a <= 0.42 && val >= 0.58) return "calm";
  if (a <= 0.42 && val <= 0.42) return "flat";
  if (a <= 0.42) return "subdued";
  if (a >= 0.58) return "animated";
  return "steady";
}

const hasVoice = (r) => !!r.voice_raw && Object.keys(r.voice_raw).length > 0;

export function fuse(rows, c) {
  if (!rows.length) return [];
  const voiced = rows.map(hasVoice);
  const times = rows.map((r) => (r.start + r.end) / 2);
  const rel = rows.map((r, i) => (voiced[i] ? voiceReliability(r.prosody, r.end - r.start) : 0));
  const cal = rows.map((r, i) => (voiced[i] ? calibrate(r.voice_raw, c) : [0.5, 0.5, 0.5]));
  const idx = voiced.flatMap((v, i) => (v ? [i] : []));
  if (idx.length >= 3 && c.smoothing_tau > 0) {
    const sm = smooth(
      idx.map((i) => times[i]),
      idx.map((i) => cal[i]),
      idx.map((i) => Math.max(rel[i], 0.05)),
      c.smoothing_tau,
    );
    idx.forEach((i, k) => (cal[i] = sm[k]));
  }
  return rows.map((r, i) => {
    const voice = voiced[i] ? Object.fromEntries(DIMS.map((d, k) => [d, round(cal[i][k])])) : null;
    const w = r.words || null;
    const words = w ? Object.fromEntries(DIMS.map((d) => [d, round(clip(w[d] ?? 0.5))])) : null;
    const nWords = r.n_words ?? wordCount(r.text);
    const rv = rel[i];
    const conf = w?.confidence ?? 0.7;
    const lex =
      w?.lexical_intensity ??
      (words ? clip(2 * Math.max(Math.abs(words.valence - 0.5), Math.abs(words.arousal - 0.5))) : 0);
    const rw = w ? wordsReliability(nWords, conf, lex) : 0;
    let z = null,
      pInc = null,
      pFull = null;
    if (voice && words) {
      z = residualZ(voice, words, nWords, conf, c);
      pFull = polarity(r.voice_raw, words, c).p;
      pInc = rv * pFull;
    }
    let status,
      type = null;
    const weak = rv < c.min_reliability || nWords < 3;
    if (pInc === null) status = "single_channel";
    else if (pInc < c.p_threshold) status = weak && pFull >= c.p_threshold ? "uncertain" : "congruent";
    else if (weak) status = "uncertain";
    else if (lex < c.neutral_text_intensity) {
      if (z[1] >= 1 && z[0] <= 0) [status, type] = ["incongruent", "tense_delivery"];
      else status = "voice_adds";
    } else [status, type] = ["incongruent", classifyResidual(z, words)];

    const perceived = {};
    for (const d of DIMS) {
      const wv = rv * c.trust_voice[d] * (status === "incongruent" ? c.prosody_boost_on_conflict : 1);
      const ww = rw * c.trust_words[d];
      if (!voice && !words) perceived[d] = 0.5;
      else if (wv + ww < 1e-6) perceived[d] = (voice || words)[d];
      else perceived[d] = ((voice ? voice[d] : 0) * wv + (words ? words[d] : 0) * ww) / (wv + ww);
      perceived[d] = round(perceived[d]);
    }
    return {
      ...r,
      n_words: nWords,
      voice,
      words: w ? { ...w, ...words } : null,
      perceived,
      voice_reliability: round(rv),
      words_reliability: round(rw),
      residual_z: z && Object.fromEntries(DIMS.map((d, k) => [d, round(z[k], 2)])),
      p_incongruent: pInc === null ? null : round(pInc),
      status,
      conflict:
        status === "incongruent"
          ? {
              type,
              message: CONFLICT_MESSAGES[type],
              strength: round(pInc * Math.sqrt(Math.max(rv, 0) * Math.max(rw, 0.2))),
            }
          : null,
      label: voice || words ? deliveryLabel(perceived) : "unknown",
    };
  });
}
