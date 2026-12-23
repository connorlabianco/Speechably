import { pickLines, signals, talkCounts, tally, feedbackLabel, canReact, coachGroup, COACH } from "./study";
import { cut } from "./sharing";
import { wav } from "./inference";

const t = (unhappy, neutral, happy) => ({ unhappy, neutral, happy });
const line = (i, more) => ({
  start: i * 5,
  end: i * 5 + 4,
  text: "one two three four five six seven eight",
  n_words: 8,
  status: "congruent",
  outcome: "match",
  mismatch_score: -0.8,
  tone: t(0, 0, 1),
  word_tone: t(0, 0.1, 0.9),
  ...more,
});
const flagged = (rank, more) => ({ outcome: "mismatch", mismatch_score: 0.9 - rank / 10, rank, ...more });
const rows = [
  line(0),
  line(1, flagged(2)),
  line(2, flagged(0, { status: "incongruent" })),
  line(3, { status: "incongruent", p_incongruent: 0.8 }),
  line(4, flagged(1)),
  line(5, { word_tone: t(0.1, 0.8, 0.1) }),
  line(6, { outcome: "unsure" }),
];

test("two strongest new flags, one old flag and one plain line with emotional words", () => {
  for (let k = 0; k < 50; k++) {
    const cards = pickLines(rows);
    const by = (kind) => cards.filter((c) => c.kind === kind).map((c) => c.index);
    expect(by("new").sort()).toEqual([2, 4]);
    expect(by("old")).toEqual([3]);
    expect(by("random")).toEqual([0]);
    expect(cards.find((c) => c.index === 2).old_flag).toBe(true);
    expect(tally(cards)).toBe("new:2 old:1 random:1");
  }
});
test("the order is shuffled evenly", () => {
  const first = {};
  for (let k = 0; k < 2000; k++) {
    const { index } = pickLines(rows)[0];
    first[index] = (first[index] || 0) + 1;
  }
  Object.values(first).forEach((n) => expect(Math.abs(n - 500)).toBeLessThan(110));
  expect(Object.keys(first).length).toBe(4);
});
test("nothing flagged means nothing to ask; the A/A check uses unflagged lines only", () => {
  expect(pickLines([line(0), line(1)])).toEqual([]);
  const cards = pickLines([...rows, line(7), line(8)], { aa: true });
  expect(cards.map((c) => c.kind).sort()).toEqual(["new", "random"]);
  cards.forEach((c) => expect([0, 7, 8]).toContain(c.index));
});
test("a line's stored numbers never include its words, and a recording is counted with or without flags", () => {
  const r = line(0, { voice_raw: { valence: 0.6, arousal: 0.5, dominance: 0.4 }, voice_reliability: 1, prosody: { snr_db: 30 } });
  const s = signals(r);
  expect(Object.values(s).every(Number.isFinite)).toBe(true);
  expect(s.voice_happy).toBe(1);
  expect(JSON.stringify(s)).not.toMatch(/one|two|three/);
  expect(talkCounts(rows)).toEqual({ lines: 7, unclear: 1, new_flags: 3, old_flags: 2, both_flags: 1, plain_lines: 1, seconds: 34 });
  expect(talkCounts([line(0), line(1)])).toMatchObject({ lines: 2, new_flags: 0, plain_lines: 2 });
});
test("a shared clip holds exactly the chosen line", async () => {
  if (!Blob.prototype.arrayBuffer)
    // eslint-disable-next-line no-extend-native
    Blob.prototype.arrayBuffer = function () {
      return new Promise((done) => {
        const r = new FileReader();
        r.onload = () => done(r.result);
        r.readAsArrayBuffer(this);
      });
    };
  const samples = Float32Array.from({ length: 32000 }, (_, i) => (i >= 8000 && i < 16000 ? 0.5 : 0));
  const part = await cut(wav(samples), 0.5, 1);
  const v = new DataView(await part.arrayBuffer());
  expect(v.getUint32(40, true)).toBe(16000);
  expect(part.size).toBe(44 + 16000);
  expect(v.getInt16(44, true)).toBe(16383);
  expect(v.getInt16(44 + 15998, true)).toBe(16383);
  await expect(cut(new Blob(["not audio"]), 0, 1)).rejects.toThrow();
});

test("a reaction is about the label the person sees", () => {
  expect(feedbackLabel(line(0, flagged(0, { strength: "strong" })))).toBe("strong");
  expect(feedbackLabel(line(0, flagged(4, { strength: "possible" })))).toBe("possible");
  expect(feedbackLabel(line(0))).toBe("match");
  expect(feedbackLabel(line(0, { outcome: "neutral" }))).toBe("neutral");
  expect(feedbackLabel(line(0, { outcome: "unsure" }))).toBe("unsure");
  expect(feedbackLabel(line(0, { end: 1 }))).toBe("match"); // pace never replaces the tone label
  expect(feedbackLabel(line(0, { edited: true }))).toBe(null);
  expect(feedbackLabel(line(0, { outcome: undefined }))).toBe(null);
});
test("reactions need a study and a review saved on this device", () => {
  expect(canReact({ study: null }, "a")).toBe(false);
  expect(canReact({ study: "pilot" }, "a")).toBe(false); // never joined
  localStorage.setItem("speechably.study", JSON.stringify({ session: "s" }));
  expect(canReact({ study: "pilot" }, "a-b")).toBe(true);
  for (const id of [undefined, "cloud-1", "12"]) expect(canReact({ study: "pilot" }, id)).toBe(false);
  localStorage.setItem("speechably.study", JSON.stringify({ out: true }));
  expect(canReact({ study: "pilot" }, "a-b")).toBe(false);
  localStorage.clear();
});

test("the coach test only counts people in the study; everyone else gets the full coach", async () => {
  const full = { notes: true, counted: false };
  localStorage.clear();
  expect(await coachGroup(undefined)).toEqual(full);
  expect(await coachGroup({ coach_test: true })).toEqual(full); // never joined
  const as = (v) => localStorage.setItem("speechably.study", JSON.stringify(v));
  as({ session: "s", phase: "main", coach: "plain" });
  expect(await coachGroup({ coach_test: false })).toEqual(full);
  expect(await coachGroup({ coach_test: true })).toEqual({ notes: false, counted: true });
  as({ session: "s", phase: "aa", coach: "plain" });
  expect(await coachGroup({ coach_test: true })).toEqual({ notes: true, counted: true }); // both groups alike
  as({ out: true });
  expect(await coachGroup({ coach_test: true })).toEqual(full);
  localStorage.clear();
});
test("the coach version is raised when what it sends changes", () => {
  const crypto = require("crypto");
  const fs = require("fs");
  const now = crypto
    .createHash("sha256")
    .update(["coachContext.js", "coachNotes.json"].map((f) => fs.readFileSync("src/studio/" + f, "utf8").replace(/\r/g, "")).join(""))
    .digest("hex")
    .slice(0, 12);
  // Changed the instructions or the notes? Raise COACH in study.js, then update this line.
  expect([COACH, now]).toEqual(["coach-2", "9da95051b75e"]);
});
