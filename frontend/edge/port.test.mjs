import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import path from "node:path";
import { fuse } from "../public/fusion.mjs";
import { encodeText, voiceForWindows, wordsFromZ, wordsToRows } from "../public/scoring.mjs";
import { detectSpeech, acousticWindows, percentile } from "../public/audio.mjs";

const read = (file) => JSON.parse(readFileSync(new URL(file, import.meta.url)));
const fixtures = process.env.SPEECHABLY_FIXTURES;

test("fusion matches the Python cases in fixtures/expected/fusion.json", { skip: !fixtures && "set SPEECHABLY_FIXTURES" }, () => {
  const c = read("../public/calibration.json");
  const { cases } = JSON.parse(readFileSync(path.join(fixtures, "expected", "fusion.json"), "utf8"));
  for (const k of cases) {
    const got = fuse(k.input.map((u) => ({ ...u })), c);
    k.output.forEach((e, i) => {
      assert.equal(got[i].status, e.status, k.name);
      assert.equal(got[i].conflict?.type ?? null, e.conflict?.type ?? null, k.name);
      assert.equal(got[i].p_incongruent, e.p_incongruent, k.name);
      assert.deepEqual(got[i].voice, e.voice, k.name);
      assert.deepEqual(got[i].residual_z, e.residual_z, k.name);
      assert.deepEqual(got[i].perceived, e.perceived, k.name);
      assert.equal(got[i].label, e.label, k.name);
    });
  }
});

test("rows without words or voice are single_channel instead of failing", () => {
  const c = read("../public/calibration.json");
  const base = { start: 0, end: 3, text: "one two three four", prosody: { speech_ratio: 1, snr_db: 30, clipping: 0 } };
  const [a, b] = fuse([{ ...base, voice_raw: { valence: 0.4, arousal: 0.5, dominance: 0.5 } },
    { ...base, start: 4, end: 7, voice_raw: {}, words: { valence: 0.8, arousal: 0.5, dominance: 0.5, confidence: 0.85, lexical_intensity: 0.6 } }], c);
  assert.equal(a.status, "single_channel");
  assert.equal(b.status, "single_channel");
});

test("long sentences keep </s> after truncation, as the Python tokenizer does", () => {
  const tok = (t) => ({ input_ids: { data: [0, ...t.split(" ").map((_, i) => 100 + i), 2] } });
  tok.sep_token_id = 2;
  const ids = encodeText(tok, Array(200).fill("w").join(" "), 128);
  assert.equal(ids.length, 128);
  assert.equal(ids[127], 2);
  assert.deepEqual(encodeText(tok, "a b", 128), [0, 100, 101, 2]);
});

test("voice windows: short ones skipped, each clipped to [0, 1], duration-weighted", async () => {
  const audio = new Float32Array(16000 * 12);
  const seen = [];
  const run = async (x) => (seen.push(x.length), [1.4, 0.5, 0.2]); // [arousal, dominance, valence]
  const v = await voiceForWindows(run, audio, [[0, 0.2], [0.2, 0.6], [0.6, 10.6]], ["arousal", "dominance", "valence"]);
  assert.deepEqual(seen, [8000, 160000]); // 0.2 s skipped, 0.4 s padded to 0.5 s
  assert.deepEqual(v, { arousal: 1, dominance: 0.5, valence: 0.2 });
});

test("text scores, confidence and lexical intensity follow text_affect.py", () => {
  const w = wordsFromZ([2.5, -0.4, 0.1], ["valence", "arousal", "dominance"], "I love this so much");
  assert.deepEqual(w, { valence: 0.95, arousal: 0.428, dominance: 0.518, confidence: 0.85, lexical_intensity: 1, sarcasm_possible: false });
  assert.equal(wordsFromZ([0, 0, 0], ["valence", "arousal", "dominance"], "Okay.").confidence, 0.6);
});

test("VAD and windowing helpers", () => {
  assert.equal(percentile([1, 2, 3, 4], 50), 2.5);
  assert.deepEqual(acousticWindows(0, 25, []).map((w) => w.map((x) => +x.toFixed(3))), [[0, 8.333], [8.333, 16.667], [16.667, 25]]);
  assert.deepEqual(acousticWindows(0, 14, [[6.8, 7.2]]), [[0, 7], [7, 14]]);
  const x = new Float32Array(32000);
  for (let i = 8000; i < 24000; i++) x[i] = 0.3 * Math.sin(i / 7);
  assert.deepEqual(detectSpeech(x).regions().map((r) => r.map((t) => +t.toFixed(2))), [[0.49, 1.51]]);
  assert.equal(detectSpeech(new Float32Array(32000)).speech.some(Boolean), false); // digital silence
  const hum = Float32Array.from({ length: 32000 }, (_, i) => 0.05 * Math.sin((2 * Math.PI * 60 * i) / 16000));
  assert.equal(detectSpeech(hum).speech.some(Boolean), false); // steady hum
});

test("Whisper words become sentence rows split at punctuation and long pauses", () => {
  const w = (text, a, b) => ({ text, timestamp: [a, b] });
  const rows = wordsToRows([w(" That", 0.5, 0.7), w(" happened.", 0.7, 1.4), w(" I'm", 2.0, 2.2), w(" on", 2.2, 2.3),
    w(" my", 2.3, 2.4), w(" way", 3.4, 3.7), w(" Okay", 3.8, 4.1), w(" ", 4.1, 4.1), w(" now", 4.2, null)], 4.5);
  assert.deepEqual(rows.map((r) => r.text), ["That happened.", "I'm on my", "way Okay now"]);
  assert.deepEqual(rows.map((r) => [r.start, r.end]), [[0.5, 1.4], [2.0, 2.4], [3.4, 4.2]]);
  assert.deepEqual(wordsToRows([], 3), []);
  assert.deepEqual(wordsToRows([w(" late", 2.9, 3.6)], 3), [{ start: 2.9, end: 3, text: "late" }]);
  assert.equal(wordsToRows([w(" It's", 0, 0.2), w(" 11", 0.2, 0.4), w(" o", 0.4, 0.5), w("'clock.", 0.5, 0.8)], 1)[0].text, "It's 11 o'clock.");
});
