// Browser-port parity: runs public/{audio,scoring,fusion}.mjs with onnxruntime-web 1.22.0 (WASM) and
// Transformers.js 3.8.1 on the fixture clips, starting from the same Whisper rows as the Python trace,
// and compares every stage with the Python pipeline. Also replays fixtures/expected/fusion.json.
//   node parity_browser.mjs <frontend_public> <trace.json> <fixtures> <voice.onnx> <text.onnx> <tokenizer_dir> <out.json>
import * as ort from "onnxruntime-web";
import { AutoTokenizer, env } from "@huggingface/transformers";
import fs from "node:fs";
import path from "node:path";

const [pub, tracePath, fixDir, voicePath, textPath, tokDir, outPath] = process.argv.slice(2);
const { detectSpeech, buildUtterances, utteranceProsody } = await import(path.resolve(pub, "audio.mjs"));
const { scoreAudio, encodeText, wordsFromZ, wordCount } = await import(path.resolve(pub, "scoring.mjs"));
const { fuse } = await import(path.resolve(pub, "fusion.mjs"));
const cfg = JSON.parse(fs.readFileSync(path.resolve(pub, "calibration.json"), "utf8"));
ort.env.wasm.numThreads = 4;
const DIMS = ["valence", "arousal", "dominance"];
const maxAbs = (a, b, keys) => Math.max(...keys.map((k) => Math.abs((a?.[k] ?? NaN) - (b?.[k] ?? NaN))));

function readWav(p) {
  const b = fs.readFileSync(p);
  let o = 12;
  while (o < b.length) {
    const id = b.toString("ascii", o, o + 4), size = b.readUInt32LE(o + 4);
    if (id === "data") {
      const out = new Float32Array(size / 2);
      for (let i = 0; i < out.length; i++) out[i] = b.readInt16LE(o + 8 + 2 * i) / 32768;
      return out;
    }
    o += 8 + size + (size % 2);
  }
}

const report = { fusion_fixtures: [], clips: {} };

// 1) fusion on hand-built cases
const ff = JSON.parse(fs.readFileSync(path.join(fixDir, "expected", "fusion.json"), "utf8"));
for (const c of ff.cases) {
  const got = fuse(c.input.map((u) => ({ ...u })), cfg);
  const rows = c.output.map((e, i) => ({
    status_ok: got[i].status === e.status,
    type_ok: (got[i].conflict?.type ?? null) === (e.conflict?.type ?? null),
    p_diff: e.p_incongruent === null ? (got[i].p_incongruent === null ? 0 : 1) : Math.abs(got[i].p_incongruent - e.p_incongruent),
    voice_diff: e.voice ? maxAbs(got[i].voice, e.voice, DIMS) : 0,
    z_diff: e.residual_z ? maxAbs(got[i].residual_z, e.residual_z, DIMS) : 0,
    perceived_diff: maxAbs(got[i].perceived, e.perceived, DIMS),
    rw_diff: Math.abs(got[i].words_reliability - e.words_reliability),
    rv_diff: Math.abs(got[i].voice_reliability - e.voice_reliability),
    label_ok: got[i].label === e.label,
  }));
  report.fusion_fixtures.push({ name: c.name, rows });
}
const fr = report.fusion_fixtures.flatMap((c) => c.rows);
console.log("fusion fixtures:", fr.length, "rows; status", fr.filter((r) => r.status_ok).length, "type", fr.filter((r) => r.type_ok).length,
  "label", fr.filter((r) => r.label_ok).length, "| max diff p", Math.max(...fr.map((r) => r.p_diff)), "voice", Math.max(...fr.map((r) => r.voice_diff)),
  "z", Math.max(...fr.map((r) => r.z_diff)), "perceived", Math.max(...fr.map((r) => r.perceived_diff)), "rw", Math.max(...fr.map((r) => r.rw_diff)), "rv", Math.max(...fr.map((r) => r.rv_diff)));

// 2) full pipeline on the clips, from the same Whisper rows
const trace = JSON.parse(fs.readFileSync(tracePath, "utf8"));
const vs = await ort.InferenceSession.create(fs.readFileSync(voicePath), { executionProviders: ["wasm"] });
const ts = await ort.InferenceSession.create(fs.readFileSync(textPath), { executionProviders: ["wasm"], extra: { session: { disable_quant_qdq: "1" } } });
env.allowRemoteModels = false; env.localModelPath = path.dirname(tokDir);
const tok = await AutoTokenizer.from_pretrained(path.basename(tokDir));
const voiceDims = ["arousal", "dominance", "valence"], textDims = DIMS;
const tensor = (ids) => new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
for (const [file, t] of Object.entries(trace)) {
  const audio = readWav(path.join(fixDir, "audio", file));
  const vad = detectSpeech(audio);
  const vadSame = vad.speech.filter((s, i) => s === t.vad.speech[i]).length / t.vad.speech.length;
  const { utterances, textOk } = buildUtterances(t.raw_rows, vad, audio.length / 16000);
  const { records } = await scoreAudio({
    audio, rows: t.raw_rows, voiceDims,
    runVoice: async (x) => Array.from((await vs.run({ audio: new ort.Tensor("float32", x, [1, x.length]) })).vad.data),
  });
  if (textOk) for (const r of records) {
    const ids = encodeText(tok, r.text.trim() || ".", 128);
    r.words = wordsFromZ(Array.from((await ts.run({ input_ids: tensor(ids), attention_mask: tensor(ids.map(() => 1)) })).vad.data), textDims, r.text);
  }
  const fused = fuse(records, cfg);
  const py = t.records, pf = t.fused;
  const n = Math.min(py.length, records.length);
  const per = [];
  for (let i = 0; i < n; i++) {
    per.push({
      bounds_diff: Math.max(Math.abs(utterances[i].start - py[i]._start), Math.abs(utterances[i].end - py[i]._end)),
      windows_same: JSON.stringify(utterances[i].windows.map((w) => w.map((v) => +v.toFixed(6)))) === JSON.stringify(py[i]._windows.map((w) => w.map((v) => +v.toFixed(6)))),
      prosody_diff: maxAbs(records[i].prosody, py[i].prosody, ["speech_ratio", "snr_db", "clipping", "rms_db"]),
      pitch_diff: maxAbs(records[i].prosody, py[i].prosody, ["f0_median_hz", "pitch_range_semitones"]),
      voice_raw_diff: maxAbs(records[i].voice_raw, py[i].voice_raw, DIMS),
      words_diff: py[i].words ? maxAbs(records[i].words, py[i].words, DIMS) : 0,
      lex_diff: py[i].words ? Math.abs(records[i].words.lexical_intensity - py[i].words.lexical_intensity) : 0,
      status: [fused[i].status, pf[i].status],
      type: [fused[i].conflict?.type ?? null, pf[i].conflict?.type ?? null],
      p: [fused[i].p_incongruent, pf[i].p_incongruent],
    });
  }
  report.clips[file] = { utterances: [records.length, py.length], text_ok: [textOk, t.text_ok], vad_frame_agreement: vadSame,
    noise_floor: [vad.noiseFloor, t.vad.noise_floor], per };
  console.log(file, "utts", records.length, "/", py.length, "vad", vadSame.toFixed(4),
    per.map((p) => `[bnd ${p.bounds_diff.toExponential(1)} win ${p.windows_same} pros ${p.prosody_diff.toFixed(3)} pitch ${p.pitch_diff.toFixed(2)} voice ${p.voice_raw_diff.toFixed(4)} words ${p.words_diff.toFixed(4)} ${p.status.join("/")} ${p.type.join("/")} p ${p.p.join("/")}]`).join(" "));
}
fs.writeFileSync(outPath, JSON.stringify(report, null, 1));
