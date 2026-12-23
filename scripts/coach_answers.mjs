// Compares versions of the coach's instructions, scores the best one, and makes a sheet for
// blind rating with and without the research notes. Plan: reports/coach/answers_plan.md
// Uses your own Gemini key, read from the GEMINI_API_KEY environment variable and never saved.
//   npm install --no-save @huggingface/transformers@3.8.1
//   node scripts/coach_answers.mjs          ask (if it stops, run it again to continue)
//   node scripts/coach_answers.mjs score    read the filled-in ratings.csv
// Files go to coach-answers/run2/, which is not committed.
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { versions, readFits } from "./coach_prompts.mjs";
const root = resolve(import.meta.dirname, "..");
const out = join(root, "coach-answers", "run2");
const read = (p) => readFileSync(join(root, p), "utf8");
const json = (p) => JSON.parse(read(p));
const log = join(out, "answers.jsonl"),
  sheet = join(out, "ratings.csv"),
  hidden = join(out, "key.json");
const saved = () =>
  existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").filter(Boolean).map(JSON.parse) : [];
let seed = 7;
const random = () => ((seed = (seed * 48271) % 2147483647) - 1) / 2147483646;

if (process.argv[2] === "score") {
  // Prefer: A, B or same. The middle column is written last, so commas in answers do not matter.
  const sides = JSON.parse(readFileSync(hidden));
  const picks = [...readFileSync(sheet, "utf8").matchAll(/^"?(q\d+)"?[,;]"?\s*(A|B|same)?\s*"?[,;]/gim)];
  const diff = picks
    .filter((m) => m[2])
    .map(([, q, side]) => (/same/i.test(side) ? 0 : sides[q] === side.toUpperCase() ? 1 : -1));
  if (!diff.length) throw Error("No ratings yet. Write A, B or same in the better column of " + sheet);
  const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  const boot = Array.from({ length: 10000 }, () =>
    mean(diff.map(() => diff[Math.floor(random() * diff.length)])),
  ).sort((a, b) => a - b);
  const n = (v) => diff.filter((d) => d === v).length;
  console.log(`${diff.length} rated: with notes better ${n(1)}, without better ${n(-1)}, same ${n(0)}`);
  console.log(`Net preference ${mean(diff).toFixed(2)} (95% interval ${boot[249].toFixed(2)} to ${boot[9749].toFixed(2)})`);
  process.exit();
}

const strip = (s) => s.replace(/^import [\s\S]*?;$/gm, "").replace(/^export /gm, "");
const app = new Function(
  "sample",
  ["review", "search", "coachContext"].map((f) => strip(read(`frontend/src/studio/${f}.js`))).join("\n") +
    ";return{demo,noteText,similarity,pick,talkSummary,transcriptLine,paced,plain}",
)(json("frontend/src/sample.json"));
const key = process.env.GEMINI_API_KEY;
if (!key) throw Error("Set GEMINI_API_KEY first.");
const model = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
const notes = json("frontend/src/studio/coachNotes.json");
const { questions } = json("reports/coach/questions.json");
const part = (split, useful) => questions.filter((q) => q.split === split && !!q.relevant.length === useful);
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));

const { pipeline } = createRequire(join(process.cwd(), "x.js"))("@huggingface/transformers");
const embed = await pipeline("feature-extraction", "Xenova/multi-qa-MiniLM-L6-cos-v1", {
  revision: "3c96c1df3fec9a98a5de76e80877c8bec18498f6",
  dtype: "q8",
});
const vector = async (t) => (await embed(t, { pooling: "mean", normalize: true })).data.slice();
const docs = [];
for (const n of notes) docs.push(await vector(app.noteText(n)));

mkdirSync(out, { recursive: true });
const all = saved();
if (all.length && all[0].model !== model)
  throw Error(`${log} was made with ${all[0].model}. Set GEMINI_MODEL to that, or move the folder away.`);
const find = (q, version, arm) =>
  all.find((a) => a.q === q.site + q.id && a.version === version && a.arm === arm);

async function gemini(text, question) {
  let r;
  for (let n = 0; n <= 8; n++) {
    if (n) await wait(Number(process.env.RETRY_MS || 15000) * n);
    r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({
        system_instruction: { parts: [{ text }] },
        contents: [{ role: "user", parts: [{ text: question }] }],
      }),
    }).catch(() => ({ ok: false, status: 599 }));
    // Busy (5xx) or an empty reply: wait and ask again.
    if (r.ok) {
      const reply = (await r.json()).candidates?.[0]?.content?.parts?.map((p) => p.text).join(" ");
      if (reply) return reply;
      r = { ok: false, status: "with an empty reply" };
    } else if (r.status < 500) break;
  }
  const why = {
    404: "this key cannot use " + model,
    429: "usage limit reached. Daily limits reset at midnight Pacific time",
    400: "check the key",
    403: "check the key",
    599: "no internet connection",
  };
  console.log(`\nStopped: ${why[r.status] || "Gemini answered " + r.status}.`);
  console.log(`${all.length} answers saved in ${out}. Run the same command again to continue.`);
  process.exit(1);
}
async function answers(label, list, version, arm) {
  for (const [i, q] of list.entries()) {
    process.stdout.write(`\r${label}: ${i + 1} of ${list.length}   `);
    if (find(q, version, arm)) continue;
    const v = await vector(q.question);
    const found =
      arm === "notes"
        ? app.pick(docs.map((d) => app.similarity(d, v)), -Infinity).map((n) => notes[n])
        : [];
    const raw = await gemini(versions[version](app, app.demo, found), q.question);
    const { reply, allowed } = version === "check" && arm === "notes"
      ? readFits(raw, found.length)
      : { reply: raw, allowed: found.map((_, n) => n + 1) };
    const numbers = [...reply.matchAll(/\[(?:stud(?:y|ies)\s*|sources?\s*)?([\d\s,;and]+)\]/gi)].flatMap((m) =>
      (m[1].match(/\d+/g) || []).map(Number),
    );
    // cited: only what the FITS line allows. shown: every supplied study the reply used, as the app shows it.
    const ids = (ok) => [...new Set(numbers.filter((n) => found[n - 1] && ok(n)))].map((n) => found[n - 1].id);
    const cited = ids((n) => allowed.includes(n)),
      shown = ids(() => true);
    const row = {
      q: q.site + q.id, version, arm, model, question: q.question, relevant: q.relevant,
      supplied: found.map((n) => n.id), raw, text: app.plain(reply), cited, shown,
      invented: numbers.filter((n) => n < 1 || n > found.length).length,
    };
    all.push(row);
    appendFileSync(log, JSON.stringify(row) + "\n");
    await wait(Number(process.env.PAUSE_MS || 5000));
  }
  console.log();
}
const rows = (list, version, arm = "notes") => list.map((q) => find(q, version, arm));
const helped = (r) => r.cited.some((id) => r.relevant.includes(id));
const count = (list, f) => list.filter(f).length;
const result = (version, useful, none) => {
  const a = rows(useful, version),
    b = rows(none, version);
  return {
    useful_note_cited: [count(a, helped), a.length],
    nothing_cited_when_none_fits: [count(b, (r) => !r.cited.length), b.length],
    useful_note_supplied: [count(a, (r) => r.supplied.some((id) => r.relevant.includes(id))), a.length],
    in_the_app: {
      useful_note_cited: [count(a, (r) => r.shown.some((id) => r.relevant.includes(id))), a.length],
      nothing_cited_when_none_fits: [count(b, (r) => !r.shown.length), b.length],
    },
    invented_numbers: count([...a, ...b], (r) => r.invented),
    score: +((count(a, helped) / a.length + count(b, (r) => !r.cited.length) / b.length) / 2).toFixed(3),
  };
};
const show = (name, r) =>
  console.log(
    `  ${name.padEnd(8)} useful note cited ${r.useful_note_cited.join(" of ")}, nothing cited when none fits ${r.nothing_cited_when_none_fits.join(" of ")}, score ${r.score}`,
  );

const dev = [part("dev", true), part("dev", false).slice(0, 22)];
const names = Object.keys(versions);
for (const v of names) await answers(`Step 1 of 2, comparing versions, ${v}`, dev.flat(), v, "notes");
const report = { model, compared: Object.fromEntries(names.map((v) => [v, result(v, ...dev)])) };
names.forEach((v) => show(v, report.compared[v]));
// Listed from simplest to most complex, so a tie keeps the simpler one.
report.chosen = names.reduce((a, b) => (report.compared[b].score > report.compared[a].score ? b : a));
console.log("Chosen:", report.chosen);

const test = part("test", true),
  none = part("test", false).slice(20, 52);
await answers("Step 2 of 2, final test, with notes", [...test, ...none], report.chosen, "notes");
await answers("Step 2 of 2, final test, without notes", test, report.chosen, "plain");
report.final = result(report.chosen, test, none);
show("final", report.final);
writeFileSync(join(out, "result.json"), JSON.stringify(report, null, 2) + "\n");

const cell = (s) => '"' + s.replaceAll('"', '""').replace(/\s+/g, " ").trim() + '"';
const sides = {};
const lines = test.map((q, i) => {
  const id = "q" + (i + 1);
  const pair = ["notes", "plain"].map((arm) => find(q, report.chosen, arm).text);
  sides[id] = random() < 0.5 ? "A" : "B";
  if (sides[id] === "B") pair.reverse();
  return [id, "", q.question, ...pair].map(cell).join(",");
});
if (existsSync(sheet)) console.log("Kept the existing " + sheet);
else {
  writeFileSync(sheet, "\ufeffid,better (A / B / same),question,A,B\n" + lines.join("\n") + "\n");
  writeFileSync(hidden, JSON.stringify(sides));
}
console.log("Done. Rate the answers in " + sheet);
console.log("Do not open key.json or answers.jsonl before you finish.");
