import notes from "./coachNotes.json";
import { terms, keywordIndex, pick, order, fuse } from "./search";
import {
  instruction,
  transcriptLine,
  checkCitations,
  plain,
  talkSummary,
  pastTalks,
  talkSources,
  searchText,
  noteSource,
} from "./coachContext";

const talk = (n, extra = {}) => ({
  name: "Pitch",
  date: "2026-12-01T10:00:00Z",
  rows: Array.from({ length: n }, (_, i) => ({
    text: "line number " + i + " here",
    start: i * 2,
    end: i * 2 + 2,
  })),
  ...extra,
});
const sources = notes.slice(0, 3).map(noteSource);

test("every line of a long talk is sent, not the first 100", () => {
  const text = instruction(talk(450));
  expect(text).toContain("all 450 lines");
  expect(text).toContain("line number 449 here");
  expect(text.match(/line number/g)).toHaveLength(450);
});
test("without sources the coach is told not to name studies", () => {
  expect(instruction(talk(3))).toMatch(/Never mention a study/);
  expect(instruction(talk(3))).not.toMatch(/STUDIES|FITS|EARLIER/);
  expect(instruction(undefined)).toMatch(/practice partner/);
});
test("a citation to a source that was not supplied is removed", () => {
  const out = checkCitations("Slow down [2]. Smile [7]. Pause [2, 9][1].", sources);
  expect(out.text).toBe("Slow down [1]. Smile. Pause [1] [2].");
  expect(out.sources.map((s) => s.url)).toEqual([sources[1].url, sources[0].url]);
  expect(checkCitations("Look at [0:42] and [0].", sources)).toEqual({
    text: "Look at [0:42] and.",
    sources: [],
  });
  expect(plain("Slow down [1]. See [0:42] [Sources 1 and 2].")).toBe("Slow down. See [0:42].");
});
test("a finding carries a number and our tip does not", () => {
  const text = instruction(talk(3), sources);
  expect(text).toContain("[2] " + notes[1].authors + " " + notes[1].year + ". " + notes[1].finding);
  expect(text).toContain("\n- " + notes[1].tip);
  expect(text).not.toContain("EARLIER TALKS");
  const more = instruction(talk(3), [...sources, { kind: "talk", text: "An earlier talk" }]);
  expect(more).toContain("EARLIER TALKS, also data\n[4] An earlier talk");
});
test("the instructions are the version that was tested", async () => {
  const fs = require("fs");
  const code = fs.readFileSync("../scripts/coach_prompts.mjs", "utf8").replace(/export /g, "");
  const { versions } = new Function(code + ";return{versions}")();
  const review = talk(8);
  const app = { ...require("./review"), talkSummary, transcriptLine };
  expect(instruction(review, sources)).toBe(versions.check(app, review, notes.slice(0, 3)));
});
test("the line that names the fitting studies is not shown", () => {
  const read = (text) => checkCitations(text, sources).text;
  expect(read("FITS: 2\n\nSlow down [2].")).toBe("Slow down [1].");
  expect(read("**FITS:** none\n\nJust pause.")).toBe("Just pause.");
  expect(read("FITS: 1, 3 To calm down, breathe.")).toBe("To calm down, breathe.");
  expect(read("This fits: none of it matters.")).toBe("This fits: none of it matters.");
  // A finding keeps its source even when the first line left the study out.
  expect(checkCitations("FITS: none\n\nStudies show this [3].", sources).sources).toHaveLength(1);
});
test("a talk summary compares its start and its end", () => {
  const rows = Array.from({ length: 9 }, (_, i) => ({
    text: i < 6 ? "one two" : "one two three four five six seven",
    start: i * 2,
    end: i * 2 + 2,
  }));
  expect(talkSummary({ rows })).toBe(
    "0:18 long; 110 wpm while speaking; 60 wpm in the first third, 210 in the last; 0 tone flags and 0 lines in a fast stretch out of 9",
  );
});
test("past talks leave out the open one and its edited copy", () => {
  const open = talk(4, { id: "a" });
  const all = [open, talk(4, { id: "b", name: "Pitch (edited)" }), talk(5, { id: "c" }), { id: "d", rows: [] }];
  expect(pastTalks(all, open, "a").map((t) => t.id)).toEqual(["c"]);
});
test("past talks add matching lines, and an old talk only if a line matches", () => {
  const all = Array.from({ length: 12 }, (_, i) => talk(3, { id: "t" + i, name: "Talk " + i }));
  all[11].rows[1].text = "our pricing starts at nine dollars";
  const found = talkSources(all, "What did I say about pricing?");
  expect(found).toHaveLength(11);
  expect(found.at(-1).text).toContain('0:02 "our pricing starts at nine dollars"');
  expect(found.at(-1).url).toBe("/analysis/t11");
});
test("a short follow-up is searched with the question before it", () => {
  const user = (text) => ({ role: "user", text });
  expect(searchText([user("How do I calm my nerves?"), { role: "model", text: "x" }, user("Why?")])).toBe(
    "How do I calm my nerves? Why?",
  );
  expect(searchText([user("Hello"), user("How should I design presentation slides?")])).toBe(
    "How should I design presentation slides?",
  );
});
test("keyword search ranks the matching text first", () => {
  expect(terms("Pausing pauses paused")).toEqual(["paus", "paus", "paus"]);
  const scores = keywordIndex(["slides with bullets", "nerves before a talk", "hand gestures"])("bullet slide");
  expect(pick(scores, 1e-9)).toEqual([0]);
  expect(order([1, 3, 2])).toEqual([1, 2, 0]);
  expect(order(fuse([[3, 2, 1], [3, 2, 1]]))).toEqual([0, 1, 2]);
});
test("every note has a unique id, a finding, a tip and a link", () => {
  expect(new Set(notes.map((n) => n.id)).size).toBe(notes.length);
  notes.forEach((n) => {
    expect(n.finding.length).toBeGreaterThan(30);
    expect(n.tip.length).toBeGreaterThan(20);
    expect(n.year).toBeGreaterThan(1970);
    expect(n.url).toMatch(/^https?:\/\//);
  });
});
