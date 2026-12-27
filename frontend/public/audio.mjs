// Port of backend/services/segmentation.py and prosody.py, so the browser segments and gates audio
// the way the Python reference pipeline does. Audio: mono Float32Array at 16 kHz in [-1, 1].
export const SR = 16000;
const FRAME = Math.trunc(0.03 * SR); // 30 ms analysis frame
const HOP = Math.trunc(0.01 * SR); // 10 ms hop
// No speech without level contrast or above -60 dBFS (see MIN_CONTRAST_DB in segmentation.py).
const MIN_CONTRAST_DB = 3;
const MIN_SPEECH_DBFS = -60;

// numpy.percentile with linear interpolation (numpy's default).
export function percentile(values, q) {
  const a = Float64Array.from(values).sort();
  if (!a.length) return NaN;
  const pos = ((a.length - 1) * q) / 100;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, a.length - 1);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

function frameRmsDb(audio) {
  let x = audio;
  if (x.length < FRAME) {
    x = new Float32Array(FRAME);
    x.set(audio);
  }
  const n = 1 + Math.floor((x.length - FRAME) / HOP);
  const db = new Float64Array(n);
  const times = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let e = 0;
    for (let j = i * HOP; j < i * HOP + FRAME; j++) e += x[j] * x[j];
    const rms = Math.sqrt(e / FRAME + 1e-12);
    db[i] = 20 * Math.log10(rms + 1e-12);
    times[i] = (i * HOP + FRAME / 2) / SR;
  }
  return { db, times };
}

// Flip interior runs of `value` shorter than maxLen frames (blips are removed anywhere).
function fillShortRuns(mask, value, maxLen) {
  const m = mask.slice();
  const n = m.length;
  let i = 0;
  while (i < n) {
    if (m[i] === value) {
      let j = i;
      while (j < n && m[j] === value) j++;
      const interior = i > 0 && j < n;
      if (j - i < maxLen && (interior || value)) m.fill(!value, i, j);
      i = j;
    } else i++;
  }
  return m;
}

export class Vad {
  constructor(speech, times, db, noiseFloor, threshold) {
    Object.assign(this, { speech, times, db, noiseFloor, threshold });
  }
  regions() {
    const out = [];
    const half = HOP / SR / 2;
    let run = false,
      start = 0;
    for (let i = 0; i < this.speech.length; i++) {
      const t = this.times[i];
      if (this.speech[i] && !run) {
        start = t - half;
        run = true;
      } else if (!this.speech[i] && run) {
        out.push([Math.max(0, start), t - half]);
        run = false;
      }
    }
    if (run) out.push([Math.max(0, start), this.times[this.times.length - 1] + half]);
    return out;
  }
  pauses(minLen = 0.25) {
    const r = this.regions();
    const out = [];
    for (let i = 1; i < r.length; i++) if (r[i][0] - r[i - 1][1] >= minLen) out.push([r[i - 1][1], r[i][0]]);
    return out;
  }
  speechTime(start, end) {
    let n = 0;
    for (let i = 0; i < this.times.length; i++)
      if (this.times[i] >= start && this.times[i] < end && this.speech[i]) n++;
    return (n * HOP) / SR;
  }
}

// Adaptive energy VAD (segmentation.detect_speech).
export function detectSpeech(audio, minSpeech = 0.12, fillGap = 0.2) {
  const { db, times } = frameRmsDb(audio);
  const noiseFloor = percentile(db, 3);
  const loud = percentile(db, 95);
  let threshold = Math.max(noiseFloor + 6, noiseFloor + 0.35 * (loud - noiseFloor), -55);
  threshold = Math.min(threshold, loud - 12);
  if (loud - noiseFloor < MIN_CONTRAST_DB || loud < MIN_SPEECH_DBFS)
    return new Vad(new Array(db.length).fill(false), times, db, noiseFloor, threshold);
  let speech = Array.from(db, (v) => v > threshold);
  speech = fillShortRuns(speech, false, Math.trunc((fillGap * SR) / HOP));
  speech = fillShortRuns(speech, true, Math.trunc((minSpeech * SR) / HOP));
  return new Vad(speech, times, db, noiseFloor, threshold);
}

// Split [start, end] at internal pauses so no window exceeds maxWindow seconds.
export function acousticWindows(start, end, pauses, maxWindow = 10) {
  if (end - start <= maxWindow) return [[start, end]];
  const inner = pauses.map(([a, b]) => (a + b) / 2).filter((m) => start + 1 < m && m < end - 1);
  if (!inner.length) {
    const n = Math.ceil((end - start) / maxWindow);
    const edges = Array.from({ length: n + 1 }, (_, i) => start + ((end - start) * i) / n);
    return edges.slice(0, -1).map((a, i) => [a, edges[i + 1]]);
  }
  const target = (start + end) / 2;
  let cut = inner[0];
  for (const m of inner) if (Math.abs(m - target) < Math.abs(cut - target)) cut = m;
  return [...acousticWindows(start, cut, pauses, maxWindow), ...acousticWindows(cut, end, pauses, maxWindow)];
}

function snap(t, pauses, tol) {
  let best = t,
    bestD = tol;
  for (const [p0, p1] of pauses) {
    const mid = (p0 + p1) / 2;
    const d = p0 <= t && t <= p1 ? 0 : Math.abs(mid - t);
    if (d <= bestD) {
      best = mid;
      bestD = d;
    }
  }
  return best;
}

function trimToSpeech(u, vad) {
  let first = -1,
    last = -1;
  for (let i = 0; i < vad.times.length; i++) {
    const t = vad.times[i];
    if (t >= u.start && t < u.end && vad.speech[i]) {
      if (first < 0) first = t;
      last = t;
    }
  }
  if (first < 0) return u;
  return { ...u, start: Math.max(u.start, first - 0.05), end: Math.min(u.end, last + 0.05) };
}

function utterancesFromVad(vad, duration, maxWindow) {
  const regions = vad.regions();
  if (!regions.length) return [];
  const groups = [[regions[0]]];
  for (const r of regions.slice(1)) {
    const cur = groups[groups.length - 1];
    if (r[0] - cur[cur.length - 1][1] < 0.6 && r[1] - cur[0][0] <= maxWindow) cur.push(r);
    else groups.push([r]);
  }
  const pauses = vad.pauses();
  const out = [];
  for (const g of groups) {
    const s = g[0][0],
      e = g[g.length - 1][1];
    if (e - s < 0.4) continue;
    const u = { start: s, end: Math.min(e, duration), text: "" };
    u.windows = acousticWindows(u.start, u.end, pauses, maxWindow);
    out.push(u);
  }
  return out;
}

// Rows that fail `ok` have no usable length. Their words are kept: they join the line before, or the next one.
export function keepWords(rows, ok) {
  const out = [];
  let waiting = "";
  for (const r of rows) {
    if (ok(r)) {
      out.push(waiting ? { ...r, text: `${waiting} ${r.text}` } : r);
      waiting = "";
    } else if (out.length) out[out.length - 1] = { ...out[out.length - 1], text: `${out[out.length - 1].text} ${r.text}` };
    else waiting = `${waiting} ${r.text}`.trim();
  }
  return out;
}

// Transcript rows -> analysis units (segmentation.build_utterances). Returns { utterances, textOk }.
export function buildUtterances(raw, vad, duration, snapTol = 0.8, minSpeech = 1.2, maxWindow = 10) {
  const pauses = vad.pauses();
  let items = [];
  for (const r of raw || []) {
    let s = Number(r.start ?? 0),
      e = Number(r.end ?? 0);
    if (!Number.isFinite(s) || !Number.isFinite(e)) continue;
    const text = String(r.text ?? "").trim();
    s = Math.max(0, Math.min(s, duration));
    e = Math.max(0, Math.min(e, duration));
    if (text) items.push({ start: s, end: e, text });
  }
  items.sort((a, b) => a.start - b.start);
  items = keepWords(items, (u) => u.end - u.start >= 0.05);
  if (!items.length) return { utterances: utterancesFromVad(vad, duration, maxWindow), textOk: false };
  for (const u of items) {
    u.start = snap(u.start, pauses, snapTol);
    u.end = snap(u.end, pauses, snapTol);
  }
  for (let i = 1; i < items.length; i++) {
    const a = items[i - 1],
      b = items[i];
    if (b.start < a.end) {
      const mid = (a.end + b.start) / 2;
      a.end = mid;
      b.start = mid;
    }
  }
  items = keepWords(items, (u) => u.end - u.start > 0.05).map((u) => trimToSpeech(u, vad));
  if (!items.length) return { utterances: utterancesFromVad(vad, duration, maxWindow), textOk: false };
  const merged = [];
  for (const u of items) {
    const prev = merged[merged.length - 1];
    if (prev && (vad.speechTime(u.start, u.end) < minSpeech || vad.speechTime(prev.start, prev.end) < minSpeech)) {
      if (u.start - prev.end < 1.5) {
        prev.end = Math.max(prev.end, u.end);
        prev.text = `${prev.text} ${u.text}`.trim();
        continue;
      }
    }
    merged.push({ ...u });
  }
  for (const u of merged) u.windows = acousticWindows(u.start, u.end, pauses, maxWindow);
  return { utterances: merged, textOk: true };
}

function f0Autocorr(frame, fmin = 60, fmax = 400) {
  const n = frame.length;
  let mean = 0;
  for (const v of frame) mean += v;
  mean /= n;
  const f = Float64Array.from(frame, (v) => v - mean);
  let energy = 0;
  for (const v of f) energy += v * v;
  if (energy < 1e-6) return 0;
  const lo = Math.trunc(SR / fmax),
    hi = Math.trunc(SR / fmin);
  if (hi >= n) return 0;
  let lag = lo,
    best = -Infinity;
  for (let k = lo; k < hi; k++) {
    let c = 0;
    for (let i = 0; i + k < n; i++) c += f[i] * f[i + k];
    if (c > best) {
      best = c;
      lag = k;
    }
  }
  return best / energy < 0.35 ? 0 : SR / lag;
}

const round = (x, d) => Math.round(x * 10 ** d) / 10 ** d;

// Per-utterance prosody (prosody.utterance_prosody). speech_ratio, snr_db and clipping feed voice reliability.
export function utteranceProsody(audio, vad, start, end) {
  const seg = audio.subarray(Math.trunc(start * SR), Math.trunc(end * SR));
  const dur = Math.max(1e-3, end - start);
  const speechTime = vad.speechTime(start, end);
  const db = [];
  for (let i = 0; i < vad.times.length; i++)
    if (vad.times[i] >= start && vad.times[i] < end && vad.speech[i]) db.push(vad.db[i]);
  const rmsDb = db.length ? percentile(db, 50) : -90;
  let clipped = 0;
  for (const v of seg) if (Math.abs(v) > 0.98) clipped++;
  const clipping = seg.length ? clipped / seg.length : 0;
  const win = Math.trunc(0.04 * SR),
    hop = Math.trunc(0.02 * SR);
  const step = seg.length > win ? Math.max(hop, Math.floor((seg.length - win) / 150)) : hop;
  const f0s = [];
  for (let i = 0; i < Math.max(0, seg.length - win); i += step) {
    const f0 = f0Autocorr(seg.subarray(i, i + win));
    if (f0 > 0) f0s.push(f0);
  }
  let f0Median = 0,
    range = 0;
  if (f0s.length >= 5) {
    f0Median = percentile(f0s, 50);
    const semis = f0s.map((f) => 12 * Math.log2(f / f0Median));
    range = percentile(semis, 90) - percentile(semis, 10);
  }
  return {
    speech_ratio: round(speechTime / dur, 3),
    speech_time: round(speechTime, 3),
    rms_db: round(rmsDb, 1),
    snr_db: round(rmsDb - vad.noiseFloor, 1),
    clipping: round(clipping, 4),
    f0_median_hz: round(f0Median, 1),
    pitch_range_semitones: round(range, 2),
  };
}
