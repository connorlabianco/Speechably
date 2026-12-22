import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { judge, wordTone, rank } from "../public/tone.mjs";
import { scoreWindows } from "../public/scoring.mjs";

const c = JSON.parse(readFileSync(new URL("../public/tone.json", import.meta.url)));
const tone = (unhappy, neutral, happy) => ({ unhappy, neutral, happy });
const row = (voice, words, other = {}) => ({
  start: 0, end: 3, n_words: 8, voice_reliability: 1, tone: voice, word_tone: words, ...other,
});
const one = (...a) => judge([row(...a)], c)[0];

test("words: good, bad and plain sentences lean the right way", () => {
  const good = wordTone({ valence: 2.5, arousal: 1, dominance: 0.4 }, c);
  const bad = wordTone({ valence: -2.5, arousal: 1, dominance: -0.4 }, c);
  const plain = wordTone({ valence: 0, arousal: 0, dominance: 0 }, c);
  assert.ok(good.happy > 0.9 && bad.unhappy > 0.9 && plain.neutral > 0.5);
  for (const t of [good, bad, plain]) assert.ok(Math.abs(t.unhappy + t.neutral + t.happy - 1) < 0.001);
});

test("the four outcomes, and both directions of a mismatch", () => {
  const sour = one(tone(0.95, 0.04, 0.01), tone(0.01, 0.02, 0.97));
  assert.deepEqual([sour.outcome, sour.strength, sour.conflict.type], ["mismatch", "strong", "sour_on_positive"]);
  const upbeat = one(tone(0.1, 0.3, 0.6), tone(0.97, 0.02, 0.01));
  assert.deepEqual([upbeat.outcome, upbeat.strength, upbeat.conflict.type], ["mismatch", "possible", "upbeat_on_serious"]);
  assert.equal(one(tone(0.01, 0.04, 0.95), tone(0.01, 0.02, 0.97)).outcome, "match");
  assert.equal(one(tone(0.05, 0.9, 0.05), tone(0.01, 0.02, 0.97)).outcome, "neutral");
  assert.equal(one(tone(0.02, 0.08, 0.9), tone(0.05, 0.9, 0.05)).outcome, "unsure");
});

test("cutoffs are inclusive and use the fitted values", () => {
  const at = (score) => one(tone((1 + score) / 2, 0, (1 - score) / 2), tone(0, 0, 1));
  assert.equal(at(c.mismatch + 0.0002).outcome, "mismatch");
  assert.notEqual(at(c.mismatch - 0.0002).outcome, "mismatch");
  assert.equal(at(c.strong).strength, "strong");
  assert.equal(at(c.strong - 0.0002).strength, "possible");
  assert.equal(at(-c.match - 0.0002).outcome, "match");
  assert.notEqual(at(-c.match + 0.0002).outcome, "match");
});

test("weak evidence is can't tell, never a match or a flag", () => {
  const voice = tone(0.95, 0.04, 0.01), happy = tone(0.01, 0.02, 0.97), sad = tone(0.97, 0.02, 0.01);
  for (const words of [happy, sad]) {
    assert.equal(one(voice, words, { voice_reliability: 0.2 }).outcome, "unsure");
    assert.equal(one(voice, words, { n_words: 2 }).outcome, "unsure");
    assert.equal(one(voice, words, { n_words: 2 }).conflict, null);
  }
});

test("a row without both channels gets no outcome, and stale results are cleared", () => {
  const [r] = judge([{ start: 0, end: 2, word_tone: tone(0, 0, 1), outcome: "mismatch", strength: "strong", rank: 0 }], c);
  assert.deepEqual([r.outcome, r.strength, r.rank], [undefined, undefined, undefined]);
});

test("flags are ranked by strength and rescoring gives the same result", () => {
  const rows = [0.6, 0.95, 0.8, 0.7].map((u, i) => ({ ...row(tone(u, 1 - u, 0), tone(0, 0, 1)), start: i }));
  const out = judge(rows, c);
  assert.deepEqual(out.map((r) => r.rank), [3, 0, 1, 2]);
  assert.deepEqual(judge(out, c), out);
});

test("flags are renumbered when one of them goes away", () => {
  const flags = [2, 0, 1].map((n) => ({ outcome: "mismatch", mismatch_score: 0.9 - n / 10, rank: n, start: n }));
  flags[1] = { ...flags[1], outcome: null, mismatch_score: null, rank: null };
  assert.deepEqual(rank(flags).map((r) => r.rank), [1, null, 0]);
});

test("tone is averaged over windows by duration, and skipped if a window lacks it", async () => {
  const audio = new Float32Array(16000 * 8);
  const dims = ["arousal", "dominance", "valence"];
  let n = 0;
  const run = async () => ({ vad: [0.5, 0.5, 0.5], tone: n++ ? [0, 0, 1] : [1, 0, 0] });
  const { tone: t } = await scoreWindows(run, audio, [[0, 6], [6, 8]], dims);
  assert.deepEqual(t, { unhappy: 0.75, neutral: 0, happy: 0.25 });
  assert.equal((await scoreWindows(async () => [0.5, 0.5, 0.5], audio, [[0, 6]], dims)).tone, null);
});
