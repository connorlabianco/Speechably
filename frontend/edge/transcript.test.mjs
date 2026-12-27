import test from "node:test";
import assert from "node:assert/strict";
import { SR, buildUtterances, detectSpeech } from "../public/audio.mjs";
import { wordsToRows } from "../public/scoring.mjs";
import { repeatedParts, repeatWarning, squeeze } from "../public/repeat.mjs";

// Tone bursts stand in for speech: [start, end] in seconds.
function recording(seconds, bursts) {
  const x = Float32Array.from({ length: seconds * SR }, (_, i) => 0.0005 * Math.sin(i));
  for (const [s, e] of bursts) for (let i = s * SR; i < e * SR; i++) x[i | 0] = 0.3 * Math.sin((2 * Math.PI * 180 * i) / SR);
  return x;
}
const said = (rows) => rows.map((r) => r.text).join(" ");

test("a word with no length joins the line before it instead of disappearing", () => {
  const w = (text, a, b) => ({ text, timestamp: [a, b] });
  const rows = wordsToRows([w(" Good", 0, 0.4), w(" morning.", 0.4, 0.9), w(" Everyone.", 2, 2), w(" Thanks.", 3, 3.5)], 5);
  assert.equal(said(rows), "Good morning. Everyone. Thanks.");
});

test("a first word with no length joins the next line", () => {
  const rows = wordsToRows([{ text: " Hi.", timestamp: [0, 0] }, { text: " Welcome.", timestamp: [1, 1.6] }], 5);
  assert.deepEqual(rows.map((r) => r.text), ["Hi. Welcome."]);
});

test("a short line whose two ends snap to the same pause keeps its words", () => {
  const x = recording(8, [[0.2, 2.4], [3.6, 7.6]]);
  const { utterances } = buildUtterances(
    [{ start: 0.2, end: 2.4, text: "Good morning," }, { start: 2.7, end: 3.2, text: "everyone." }, { start: 3.6, end: 7.6, text: "Thanks for coming today." }],
    detectSpeech(x), 8);
  assert.equal(said(utterances), "Good morning, everyone. Thanks for coming today.");
});

const varied = "We measured the wait before and after the change and the median fell from three days to twenty minutes in our first pilot. ";
const words = (text, from, to) => {
  const t = text.trim().split(/\s+/);
  return t.map((q, i) => ({ text: " " + q, timestamp: [from + ((to - from) * i) / t.length, from + ((to - from) * (i + 1)) / t.length] }));
};

test("long speech that reuses its words is not called a loop, though the whole text squeezes well", async () => {
  const chunks = Array.from({ length: 12 }, (_, i) => words(varied + varied.split(" ").reverse().join(" "), i * 30, i * 30 + 29)).flat();
  assert.ok((await squeeze(chunks.map((c) => c.text).join(""))) > 2.4);
  assert.deepEqual(await repeatedParts(chunks), []);
});

test("a decoding loop is found where it happens", async () => {
  const chunks = [...words(varied, 0, 29), ...words("of the ".repeat(60), 30, 59), ...words(varied, 60, 89)];
  assert.deepEqual(await repeatedParts(chunks), [30]);
  assert.match(repeatWarning([30, 90]), /0:30, 1:30/);
});
