// Gets coach answers with and without the research notes, for blind rating.
// Uses your own Gemini key, read from the GEMINI_API_KEY environment variable and never saved.
//   npm install --no-save @huggingface/transformers@3.8.1
//   node scripts/coach_answers.mjs          ask (stops at a usage limit; run again to continue)
//   node scripts/coach_answers.mjs score    read the filled-in ratings.csv
// Files go to coach-answers/, which is not committed.
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
const root = resolve(import.meta.dirname, "..");
const out = join(root, "coach-answers");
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
    ";return{demo,noteText,similarity,pick,noteSource,instruction,checkCitations,plain}",
)(json("frontend/src/sample.json"));
const key = process.env.GEMINI_API_KEY;
if (!key) throw Error("Set GEMINI_API_KEY first.");
// The app's own models, in its order. The first one this key can use answers every question.
const models = process.env.GEMINI_MODEL
  ? [process.env.GEMINI_MODEL]
  : [...read("frontend/src/studio/Coach.js").matchAll(/^\s*"(gemini-[\w.-]+)",$/gm)].map((m) => m[1]);
const notes = json("frontend/src/studio/coachNotes.json");
const test = json("reports/coach/questions.json").questions.filter((q) => q.split === "test");
// All test questions with a useful note, and 20 without one to see whether the coach still cites.
const asked = [...test.filter((q) => q.relevant.length), ...test.filter((q) => !q.relevant.length).slice(0, 20)];

const { pipeline } = createRequire(join(process.cwd(), "x.js"))("@huggingface/transformers");
const embed = await pipeline("feature-extraction", "Xenova/multi-qa-MiniLM-L6-cos-v1", {
  revision: "3c96c1df3fec9a98a5de76e80877c8bec18498f6",
  dtype: "q8",
});
const vector = async (t) => (await embed(t, { pooling: "mean", normalize: true })).data.slice();
const docs = [];
for (const n of notes) docs.push(await vector(app.noteText(n)));

mkdirSync(out, { recursive: true });
if (saved().length) models.splice(0, models.length, saved()[0].model);
const done = new Set(saved().map((a) => a.q + a.arm));
const pause = Number(process.env.PAUSE_MS || 7000);
for (const [i, q] of asked.entries()) {
  const v = await vector(q.question);
  const found = app.pick(docs.map((d) => app.similarity(d, v)), -Infinity);
  const id = "q" + (i + 1);
  for (const arm of ["notes", "plain"]) {
    if (done.has(id + arm)) continue;
    const sources = arm === "notes" ? found.map((n) => app.noteSource(notes[n])) : [];
    const ask = () => fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${models[0]}:generateContent`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-goog-api-key": key },
        body: JSON.stringify({
          system_instruction: { parts: [{ text: app.instruction(app.demo, sources) }] },
          contents: [{ role: "user", parts: [{ text: q.question }] }],
        }),
      },
    );
    let r = await ask();
    while (r.status === 404 && models.length > 1 && !saved().length) {
      models.shift();
      r = await ask();
    }
    // 5xx means Gemini is busy, so wait and ask again.
    for (let n = 1; r.status >= 500 && n <= 8; n++) {
      await new Promise((ok) => setTimeout(ok, Number(process.env.RETRY_MS || 15000) * n));
      r = await ask();
    }
    if (!r.ok) {
      const why = { 404: "this key cannot use " + models[0], 429: "usage limit reached, run again later", 400: "check the key", 403: "check the key" };
      console.log(`\nStopped at ${id}: ${why[r.status] || "Gemini answered " + r.status}. ${saved().length} answers saved in ${out}`);
      process.exit(1);
    }
    const raw = (await r.json()).candidates?.[0]?.content?.parts?.map((p) => p.text).join(" ") || "";
    const { text, sources: cited } = app.checkCitations(raw, sources);
    const numbers = [...raw.matchAll(/\[(\d+)\]/g)].map((m) => +m[1]);
    appendFileSync(
      log,
      JSON.stringify({
        q: id, arm, model: models[0], question: q.question, useful: q.relevant.length > 0, raw, text,
        cited: cited.map((s) => s.title),
        useful_cited: cited.filter((s) => q.relevant.includes(notes.find((n) => n.url === s.url).id)).length,
        invented_numbers: numbers.filter((n) => n < 1 || n > sources.length).length,
      }) + "\n",
    );
    process.stdout.write(`\r${id} of ${asked.length}`);
    await new Promise((ok) => setTimeout(ok, pause));
  }
}
const all = saved();
const share = (list, f) => `${list.filter(f).length} of ${list.length}`;
const arm = (a, useful) => all.filter((x) => x.arm === a && x.useful === useful);
console.log("\nCited something, useful note exists:", share(arm("notes", true), (x) => x.cited.length));
console.log("Cited a useful note:", share(arm("notes", true), (x) => x.useful_cited));
console.log("Cited something, no useful note:", share(arm("notes", false), (x) => x.cited.length));
console.log("Replies with a made-up source number, removed by the app:", share(all.filter((x) => x.arm === "notes"), (x) => x.invented_numbers));
// Citation marks are removed from the sheet, since they would show which answer had the notes.
const cell = (s) => '"' + s.replaceAll('"', '""').replace(/\s+/g, " ") + '"';
const sides = {};
const rows = asked.flatMap((q, i) => {
  const id = "q" + (i + 1);
  if (!q.relevant.length) return [];
  const [x, y] = ["notes", "plain"].map((a) => app.plain(all.find((r) => r.q === id && r.arm === a).text));
  sides[id] = random() < 0.5 ? "A" : "B";
  return [[id, "", q.question, ...(sides[id] === "A" ? [x, y] : [y, x])].map(cell).join(",")];
});
if (existsSync(sheet)) console.log("Kept the existing " + sheet);
else {
  writeFileSync(sheet, "\ufeffid,better (A / B / same),question,A,B\n" + rows.join("\n") + "\n");
  writeFileSync(hidden, JSON.stringify(sides));
  console.log("Rate the answers in " + sheet + " without opening key.json.");
}
