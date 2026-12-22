import { format, subtitles, normalize, flag, flagged, locate, note, MODEL } from "./review";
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
