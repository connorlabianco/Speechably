// Writes the example talk shown on the site from a real run of the app, so no score on it is typed by hand.
//   node browser_export/bench/run_browser.cjs run.json sample.wav      (see browser_export/bench/run_job.sh)
//   node scripts/sample_rows.mjs run.json
import fs from "node:fs";
import { fuse } from "../frontend/public/fusion.mjs";
import { judge } from "../frontend/public/tone.mjs";

const json = (f) => JSON.parse(fs.readFileSync(new URL(f, import.meta.url)));
const [run] = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const count = (t) => t.trim().split(/\s+/).length;
const tone = json("../frontend/public/tone.json");
const rows = judge(fuse(run.rows.map((r) => ({ ...r, n_words: count(r.text) })), json("../frontend/public/calibration.json")), tone);
rows.forEach((r, i) => {
  if (r.outcome !== run.rows[i].outcome) throw Error("Line " + (i + 1) + " differs from the run: " + r.outcome + " / " + run.rows[i].outcome);
});
const keep = ["start", "end", "text", "status", "voice", "words", "tone", "word_tone", "outcome", "strength", "rank", "mismatch_score", "conflict"];
const out = { version: tone.version, rows: rows.map((r) => Object.fromEntries(keep.filter((k) => r[k] !== undefined).map((k) => [k, r[k]]))) };
fs.writeFileSync(new URL("../frontend/src/sample.json", import.meta.url), JSON.stringify(out, null, 1) + "\n");
console.log(out.rows.map((r) => r.outcome).join(", "));
