// Headless Chromium: run the app's inference worker on recordings with a real model pack. Records
// wall time, per-stage timings, peak resident memory of all browser processes and the result rows.
//   node run_browser.cjs <out.json> <audio files...>   (server.cjs must be running)
// ROWS_JSON=<file>: score {file: transcript rows} instead of transcribing (isolates the models from ASR).
// TWO_PHASE=1: transcribe in one worker and score in a second one, as the app does.
const { chromium } = require("playwright");
const fs = require("node:fs");
const { execSync } = require("node:child_process");
const [out, ...files] = process.argv.slice(2);
function treeRss(pid) {
  let total = 0;
  try {
    const lines = execSync("ps -eo pid=,ppid=,rss=").toString().trim().split("\n").map((l) => l.trim().split(/\s+/).map(Number));
    const kids = new Map(); for (const [p, pp] of lines) kids.set(pp, [...(kids.get(pp) || []), p]);
    const rss = new Map(lines.map(([p, , r]) => [p, r]));
    const stack = [pid]; while (stack.length) { const p = stack.pop(); total += rss.get(p) || 0; stack.push(...(kids.get(p) || [])); }
  } catch {}
  return total / 1024;
}
(async () => {
  const results = [];
  const rowsByFile = process.env.ROWS_JSON ? JSON.parse(fs.readFileSync(process.env.ROWS_JSON, "utf8")) : null;
  for (const file of files) {
    const browser = await chromium.launch({ headless: true, args: (process.env.CHROME_ARGS || "").split(" ").filter(Boolean) });
    // Chromium runs as child processes of this Node process: sum their RSS, minus Node's own.
    const own = () => process.memoryUsage().rss / 2 ** 20;
    let peak = 0; const timer = setInterval(() => (peak = Math.max(peak, treeRss(process.pid) - own())), 200);
    const page = await browser.newPage();
    const errors = []; page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(m.text().slice(0, 300)));
    await page.goto("http://127.0.0.1:" + (process.env.PORT || 8798) + "/");
    await page.waitForFunction(() => window.ready);
    const rows = rowsByFile ? rowsByFile[file] : null;
    const r = rows ? await page.evaluate(([f, x]) => window.run(f, x), [file, rows])
      : process.env.TWO_PHASE === "1" ? await page.evaluate((f) => window.run2(f), file)
      : await page.evaluate((f) => window.run(f), file);
    clearInterval(timer);
    const summary = { file, isolated: r.isolated, threads: r.threads, device: r.device, wallMs: r.wallMs, timings: r.timings,
      peakRssMB: Math.round(peak), version: r.version, error: r.error, warnings: r.warnings, errors: errors.slice(0, 5),
      rows: (r.rows || []).map((x) => ({ start: x.start, end: x.end, text: x.text, status: x.status, p: x.p_incongruent, type: x.conflict?.type ?? null,
        voice_raw: x.voice_raw, words: x.words, tone: x.tone, word_tone: x.word_tone, outcome: x.outcome, strength: x.strength, score: x.mismatch_score, prosody: x.prosody, voice_reliability: x.voice_reliability })) };
    console.log(JSON.stringify({ ...summary, rows: summary.rows.length, outcomes: summary.rows.map((x) => x.outcome || "none").join(",") }));
    results.push(summary);
    await browser.close();
  }
  fs.writeFileSync(out, JSON.stringify(results, null, 1));
})().catch((e) => { console.error("FAIL", e); process.exit(1); });
