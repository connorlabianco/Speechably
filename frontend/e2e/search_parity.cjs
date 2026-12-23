// Runs the shipped browser search on the test questions and compares it with reports/coach/search.json.
const { chromium } = require("playwright");
const { readFileSync, writeFileSync } = require("node:fs");
const { join } = require("node:path");
const root = join(__dirname, "../..");
const read = (p) => JSON.parse(readFileSync(join(root, p)));
(async () => {
  const code = readFileSync(join(__dirname, "../src/studio/search.js"), "utf8").replace(/export /g, "");
  const { noteText, similarity, pick } = new Function(code + ";return{noteText,similarity,pick}")();
  const notes = read("frontend/src/studio/coachNotes.json");
  const { questions } = read("reports/coach/questions.json");
  const browser = await chromium.launch({ headless: true, channel: process.env.STUDIO_BROWSER || "msedge" });
  const page = await browser.newPage();
  await page.goto((process.env.STUDIO_URL || "http://127.0.0.1:8797") + "/settings");
  const out = await page.evaluate(async ([texts, asked]) => {
    const worker = new Worker("/embed.js", { type: "module" });
    const embed = (id, list) =>
      new Promise((ok, no) => {
        worker.onmessage = ({ data }) => (data.error ? no(Error(data.error)) : ok(data.vectors.map((v) => Array.from(v))));
        worker.postMessage({ id, texts: list });
      });
    const times = {};
    let t = performance.now();
    await embed(0, ["warm up"]);
    times.load_ms = Math.round(performance.now() - t);
    t = performance.now();
    const docs = await embed(1, texts);
    times.notes_ms = Math.round(performance.now() - t);
    t = performance.now();
    const qs = await embed(2, asked);
    times.per_question_ms = +((performance.now() - t) / asked.length).toFixed(1);
    return { docs, qs, times };
  }, [notes.map(noteText), questions.map((q) => q.question)]);
  await browser.close();
  const test = questions.map((q, i) => ({ ...q, i })).filter((q) => q.split === "test" && q.relevant.length);
  const hits = test.filter((q) =>
    pick(out.docs.map((d) => similarity(d, out.qs[q.i])), -Infinity).some((n) => q.relevant.includes(notes[n].id)));
  const result = { hit_at_3: +(hits.length / test.length).toFixed(3), hits: hits.length, questions: test.length, ...out.times };
  writeFileSync(join(root, "reports/coach/browser.json"), JSON.stringify(result, null, 2) + "\n");
  console.log(result, "node:", read("reports/coach/search.json").test["multi-qa-MiniLM-L6-cos-v1"].hit_at_3[0]);
})().catch((e) => { console.error(e); process.exitCode = 1; });
