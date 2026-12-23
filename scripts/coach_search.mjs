// Compares search methods for the coach. Plan: reports/coach/plan.md
//   npm install --no-save @huggingface/transformers@3.8.1
//   node scripts/coach_search.mjs         choose on the 40%, then score the 60%
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
const root = resolve(import.meta.dirname, "..");
const copy = join(mkdtempSync(join(tmpdir(), "coach-")), "search.mjs");
writeFileSync(copy, readFileSync(join(root, "frontend/src/studio/search.js")));
const { keywordIndex, similarity, order, fuse, pick, noteText } = await import(
  pathToFileURL(copy)
);
const require = createRequire(join(process.cwd(), "x.js"));
const { pipeline } = require("@huggingface/transformers");
const read = (p) => JSON.parse(readFileSync(join(root, p)));
const notes = read("frontend/src/studio/coachNotes.json");
const { questions } = read("reports/coach/questions.json");
const texts = notes.map(noteText);
const at = new Map(notes.map((n, i) => [n.id, i]));
const useful = questions.map((q) => new Set(q.relevant.map((id) => at.get(id))));

const models = {
  "all-MiniLM-L6-v2": ["Xenova/all-MiniLM-L6-v2", ""],
  "bge-small-en-v1.5": [
    "Xenova/bge-small-en-v1.5",
    "Represent this sentence for searching relevant passages: ",
    "cls",
  ],
  "multi-qa-MiniLM-L6-cos-v1": ["Xenova/multi-qa-MiniLM-L6-cos-v1", ""],
};
const keyword = keywordIndex(texts);
const scores = { keyword: questions.map((q) => keyword(q.question)) };
for (const [name, [id, prefix, pooling = "mean"]] of Object.entries(models)) {
  const embed = await pipeline("feature-extraction", id, { dtype: "q8" });
  const run = async (list) => {
    const out = [];
    for (const t of list)
      out.push((await embed(t, { pooling, normalize: true })).data.slice());
    return out;
  };
  const docs = await run(texts);
  const qs = await run(questions.map((q) => prefix + q.question));
  scores[name] = qs.map((q) => docs.map((d) => similarity(q, d)));
}
const split = (s, on) =>
  questions.flatMap((q, i) =>
    q.split === s && (on === undefined || !!q.relevant.length === on) ? [i] : [],
  );
const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
const rr = (s, i) => {
  const r = order(s).findIndex((n) => useful[i].has(n));
  return r >= 0 && r < 10 ? 1 / (r + 1) : 0;
};
const hit = (s, i, t = -Infinity) =>
  pick(s, t).some((n) => useful[i].has(n)) ? 1 : 0;
const devOn = split("dev", true),
  devOff = split("dev", false);
const mrr = (m) => mean(devOn.map((i) => rr(scores[m][i], i)));
const best = Object.keys(models).sort((a, b) => mrr(b) - mrr(a))[0];
scores.combined = questions.map((_, i) =>
  fuse([scores.keyword[i], scores[best][i]]),
);
const dev = Object.fromEntries(Object.keys(scores).map((m) => [m, mrr(m)]));
let chosen = dev[best] >= dev.keyword + 0.05 ? best : "keyword";
if (chosen === best && dev.combined >= dev[best] + 0.02) chosen = "combined";

// The combination ranks by position, so its threshold uses the embedding score.
const gate = (m) => (m === "combined" ? best : m);
function shown(m, i, t) {
  const g = scores[gate(m)][i];
  return order(scores[m][i])
    .slice(0, 3)
    .filter((n) => g[n] >= t);
}
const answered = (m, i, t) => (shown(m, i, t).some((n) => useful[i].has(n)) ? 1 : 0);
const silent = (m, i, t) => (shown(m, i, t).length ? 0 : 1);
function threshold(m) {
  const all = [...devOn, ...devOff].map((i) => Math.max(...scores[gate(m)][i]));
  let top = [-1, 0];
  for (const t of [...new Set(all)].sort((a, b) => a - b)) {
    const v =
      (mean(devOn.map((i) => answered(m, i, t))) +
        mean(devOff.map((i) => silent(m, i, t)))) /
      2;
    if (v > top[0]) top = [v, t];
  }
  return top[1];
}
let seed = 20261223;
const random = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
function interval(x) {
  const out = Array.from({ length: 10000 }, () => {
    let s = 0;
    for (let k = 0; k < x.length; k++) s += x[Math.floor(random() * x.length)];
    return s / x.length;
  }).sort((a, b) => a - b);
  return [mean(x), out[249], out[9749]].map((v) => +v.toFixed(3));
}
const on = split("test", true),
  off = split("test", false);
const report = {
  notes: notes.length,
  questions: {
    dev: [devOn.length, devOff.length],
    test: [on.length, off.length],
  },
  dev_mrr: Object.fromEntries(
    Object.entries(dev).map(([k, v]) => [k, +v.toFixed(3)]),
  ),
  best_embedding: best,
  chosen,
  test: {},
};
for (const m of Object.keys(scores)) {
  const t = threshold(m);
  const S = scores[m];
  const list = [...on, ...off].flatMap((i) =>
    shown(m, i, t).map((n) => (useful[i].has(n) ? 1 : 0)),
  );
  report.test[m] = {
    threshold: +t.toFixed(4),
    hit_at_3: interval(on.map((i) => hit(S[i], i))),
    mrr_at_10: interval(on.map((i) => rr(S[i], i))),
    answered_with_useful_note: interval(on.map((i) => answered(m, i, t))),
    silent_when_no_note: interval(off.map((i) => silent(m, i, t))),
    shown_notes_useful: +(list.length ? mean(list) : 0).toFixed(3),
  };
}
if (chosen !== "keyword") {
  const a = scores[chosen],
    b = scores.keyword;
  report.gain_over_keyword = {
    hit_at_3: interval(on.map((i) => hit(a[i], i) - hit(b[i], i))),
    mrr_at_10: interval(on.map((i) => rr(a[i], i) - rr(b[i], i))),
  };
}
writeFileSync(
  join(root, "reports/coach/search.json"),
  JSON.stringify(report, null, 2) + "\n",
);
console.log(JSON.stringify(report, null, 1));
