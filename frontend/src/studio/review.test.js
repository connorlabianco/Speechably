import { demo, format, subtitles, normalize, flag, flagged, locate, note, paced, paceNote, FAST, SLOW, MODEL } from "./review";
import sample from "../sample.json";
test("subtitle carry and duration", () => {
  expect(format(60)).toBe("1:00");
  expect(subtitles([{ text: "Hello", start: 59.9999, end: 61 }])).toContain(
    "00:01:00,000 --> 00:01:01,000",
  );
});
test("gaps and weak evidence", () => {
  const { rows } = normalize({
    transcription_data: [{ text: "Okay.", start: 3, end: 5 }],
  });
  expect(locate(rows, 2)).toBe(-1);
  expect(locate(rows, 3)).toBe(0);
  expect(flag(rows[0])).not.toBe("Matched");
});
test("only the top three tone flags show at first; weaker ones wait", () => {
  const row = { text: "one two three four", start: 0, end: 4, outcome: "mismatch", strength: "possible" };
  expect([0, 1, 2, 3, 4].map((rank) => flagged({ ...row, rank }))).toEqual([true, true, true, false, false]);
  expect(flag({ ...row, strength: "strong", rank: 0 })).toBe("Strong mismatch");
  expect(flag({ ...row, rank: 4 })).toBe("Possible mismatch");
  expect(flag({ ...row, outcome: "unsure" })).toBe("Can't tell");
  expect(flagged({ ...row, outcome: "unsure" })).toBe(false);
  expect(flag({ ...row, outcome: "neutral" })).toBe("Neutral voice");
});
test("a neutral voice on strong words gets its own tip, without a flag", () => {
  const row = { text: "one two three four", start: 0, end: 2, outcome: "neutral" };
  const t = (unhappy, neutral, happy) => ({ unhappy, neutral, happy });
  expect(note({ ...row, word_tone: t(0, 0.1, 0.9) })).toMatch(/words are positive/);
  expect(note({ ...row, word_tone: t(0.9, 0.1, 0) })).toMatch(/words are serious/);
  expect(note({ ...row, word_tone: t(0.1, 0.8, 0.1) })).toMatch(/plain statement/);
  expect(flagged({ ...row, word_tone: t(0, 0.1, 0.9) })).toBe(false);
});
test("reviews saved by the earlier version keep their labels", () => {
  const row = { text: "one two three four", start: 0, end: 4 };
  expect(flag({ ...row, status: "incongruent" })).toBe("Tone mismatch");
  expect(flag({ ...row, status: "uncertain" })).toBe("Uncertain");
  expect(flag({ ...row, status: "congruent" })).toBe("Matched");
  expect(flag(row)).toBe("Pace only");
});
test("the page and the server agree on the model version and the consent wording", () => {
  const fs = require("fs");
  expect(JSON.parse(fs.readFileSync("public/tone.json", "utf8")).version).toBe(MODEL);
  const consent = (f) => fs.readFileSync(f, "utf8").match(/CONSENT = "([\w-]+)"/)[1];
  expect(consent("src/studio/sharing.js")).toBe(consent("edge/study.mjs"));
});

const said = (n, start, end, more) => ({ text: Array(n).fill("word").join(" "), start, end, ...more });
test("a short quick line is not called fast, and pace never hides the tone label", () => {
  // Real lines that were wrongly called fast: 7 words in 1.74 s, 11 in 2.78 s, 7 in 0.98 s.
  const rows = paced([said(7, 0, 1.74, { outcome: "match" }), said(11, 3, 5.78, { outcome: "match" }), said(7, 7, 7.98, { outcome: "unsure" }),
    said(9, 9, 13), said(8, 14, 19)]);
  expect(rows.map((r) => r.fast)).toEqual([false, false, false, false, false]);
  expect(rows.slice(0, 3).map(flag)).toEqual(["Matched", "Matched", "Can't tell"]);
  expect(note(rows[0])).not.toMatch(/pause/i);
});
test("a long quick stretch is called fast, next to its tone label", () => {
  const rows = paced(Array.from({ length: 8 }, (_, i) => said(12, i * 3, i * 3 + 3, { outcome: i ? "match" : "mismatch", strength: "strong", rank: 0 })));
  expect(rows.every((r) => r.around === 240 && r.fast)).toBe(true);
  expect(flag(rows[0])).toBe("Strong mismatch");
  expect(flag(rows[1])).toBe("Matched");
  expect(flagged(rows[1])).toBe(true);
  expect(paceNote(rows[1])).toMatch(/240 words a minute/);
});
test("pace needs 15 seconds of speech and stops at a long silence", () => {
  expect(paced([said(40, 0, 6)])[0]).toMatchObject({ around: null, fast: false });
  expect(paceNote(paced([said(1, 0, 6)])[0])).toBe(null);
  const split = paced([said(40, 0, 10), said(40, 20, 30)]);
  expect(split.map((r) => r.around)).toEqual([null, null]);
  expect(paceNote(paced([said(20, 0, 16)])[0])).toMatch(/slow/);
});
test("the limits are the measured ones", () => {
  const { limits } = JSON.parse(require("fs").readFileSync("../reports/pace.json", "utf8"));
  expect([FAST, SLOW]).toEqual([limits.fast, limits.slow]);
});

test("the example talk shows a real run of the app, not typed scores", () => {
  const { rows, version } = sample;
  expect(version).toBe(MODEL);
  expect(demo.rows).toBe(rows);
  for (const r of rows) {
    const sum = r.tone.unhappy + r.tone.neutral + r.tone.happy;
    expect(Math.abs(sum - 1)).toBeLessThan(0.001);
    expect(r.mismatch_score).toBeCloseTo(-(r.tone.happy - r.tone.unhappy) * (r.word_tone.happy - r.word_tone.unhappy), 3);
  }
  expect(rows.map((r) => r.text).join(" ")).toMatch(/^Good morning, everyone\. Thanks/);
});
