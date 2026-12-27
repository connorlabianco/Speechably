// Model-side steps of the Python pipeline (acoustic_model.py, text_affect.py, pipeline.py), shared by
// the browser worker and the Node parity check. Model calls are injected, so this file has no runtime.
import { SR, detectSpeech, buildUtterances, keepWords, utteranceProsody } from "./audio.mjs";
import { TONES } from "./tone.mjs";

const clip01 = (x) => Math.min(1, Math.max(0, x));
const round = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
export const wordCount = (t) => (String(t || "").trim() ? String(t).trim().split(/\s+/).length : 0);

// The Python tokenizer keeps the first maxLength - 1 tokens and then </s>. Transformers.js 3.8.1
// `truncation: true` cuts after adding </s>, so long sentences would lose it; truncate by hand.
export function encodeText(tok, text, maxLength) {
  const ids = Array.from(tok(text).input_ids.data, Number);
  if (ids.length <= maxLength) return ids;
  return ids.slice(0, maxLength - 1).concat([tok.sep_token_id ?? 2]);
}

// text_affect.TextAffectModel.rate for one sentence. z is in the manifest's dims order.
export function wordsFromZ(z, dims, text) {
  const words = Object.fromEntries(dims.map((d, i) => [d, round(clip01(0.5 + 0.18 * z[i]), 3)]));
  const zd = Object.fromEntries(dims.map((d, i) => [d, z[i]]));
  return {
    ...words,
    confidence: wordCount(text) >= 4 ? 0.85 : 0.6,
    lexical_intensity: round(clip01(Math.max(Math.abs(zd.valence), Math.abs(zd.arousal)) / 2), 3),
    sarcasm_possible: false,
  };
}

// acoustic_model.predict_windows: windows under 0.3 s are skipped, shorter than 0.5 s are zero-padded,
// each window's scores are clipped to [0, 1], and the windows are averaged by duration. A voice model
// with a tone output returns { vad, tone }; its three probabilities are averaged the same way.
export async function scoreWindows(runVoice, audio, windows, dims) {
  const preds = [],
    tones = [],
    weights = [];
  for (const [s, e] of windows) {
    const clip = audio.subarray(Math.trunc(s * SR), Math.trunc(e * SR));
    if (clip.length < Math.trunc(0.3 * SR)) continue;
    let x = clip;
    if (x.length < Math.trunc(0.5 * SR)) {
      x = new Float32Array(Math.trunc(0.5 * SR));
      x.set(clip);
    }
    const out = await runVoice(x);
    const y = out.vad ?? out;
    if (out.tone) tones.push(out.tone);
    preds.push(Object.fromEntries(dims.map((d, i) => [d, clip01(y[i])])));
    weights.push(e - s);
  }
  if (!preds.length) return { voice: null, tone: null };
  const total = weights.reduce((a, b) => a + b, 0);
  const mean = (list, k) => round(list.reduce((a, p, i) => a + (p[k] * weights[i]) / total, 0), 4);
  return {
    voice: Object.fromEntries(dims.map((d) => [d, mean(preds, d)])),
    tone: tones.length === preds.length ? Object.fromEntries(TONES.map((t, i) => [t, mean(tones, i)])) : null,
  };
}
export const voiceForWindows = async (...args) => (await scoreWindows(...args)).voice;

// Transcript rows (Whisper chunks) + audio -> the records pipeline.analyze_upload hands to fusion.
export async function scoreAudio({ audio, rows, runVoice, voiceDims, runText, textDims, progress = () => {} }) {
  const duration = audio.length / SR;
  const vad = detectSpeech(audio);
  const { utterances, textOk } = buildUtterances(rows, vad, duration);
  const records = [];
  for (const [i, u] of utterances.entries()) {
    progress("Analyzing voice · " + (i + 1) + " / " + utterances.length);
    const { voice, tone } = await scoreWindows(runVoice, audio, u.windows.length ? u.windows : [[u.start, u.end]], voiceDims);
    const n = wordCount(u.text);
    records.push({
      start: round(u.start, 2),
      end: round(u.end, 2),
      text: u.text,
      n_words: n,
      wps: round(n / Math.max(u.end - u.start, 1e-3), 2),
      windows: u.windows,
      voice_raw: voice || {},
      ...(tone && { tone }),
      prosody: utteranceProsody(audio, vad, u.start, u.end),
    });
  }
  if (textOk && runText) {
    for (const [i, r] of records.entries()) {
      progress("Reading the words · " + (i + 1) + " / " + records.length);
      const text = r.text && r.text.trim() ? r.text : ".";
      r.words = wordsFromZ(await runText(text), textDims, r.text);
    }
  }
  return { records, textOk, vad };
}

// Whisper word timestamps -> transcript rows. A row ends after sentence punctuation or at a silence
// longer than `gap` seconds, which gives sentence-sized rows like the server's segments. Word timing
// comes from cross-attention alignment, so it does not depend on Whisper emitting timestamp tokens.
export function wordsToRows(words, duration, gap = 0.5) {
  const rows = [];
  let cur = null;
  for (const { text, timestamp } of words || []) {
    const raw = String(text || "");
    const t = raw.trim();
    if (!t) continue;
    const start = Math.max(0, timestamp?.[0] ?? cur?.end ?? 0);
    const end = Math.min(duration, timestamp?.[1] ?? start);
    if (cur && (start - cur.end > gap || /[.!?]["')\]]*$/.test(cur.text))) {
      rows.push(cur);
      cur = null;
    }
    if (!cur) cur = { start, end: Math.max(start, end), text: t };
    else {
      // Whisper marks a new word with a leading space; pieces such as "'clock" continue the last one.
      cur.end = Math.max(cur.end, end);
      cur.text += /^\s/.test(raw) ? " " + t : t;
    }
  }
  if (cur) rows.push(cur);
  return keepWords(rows, (r) => r.end > r.start);
}
