// Cuts recordings into voice windows with the app's own code (frontend/public/audio.mjs), as it does when there is no transcript.
//   node windows.mjs <folder of 16 kHz mono PCM16 WAV files> <out.json>
import fs from "node:fs";
import path from "node:path";
import { SR, acousticWindows, buildUtterances, detectSpeech, utteranceProsody } from "../../frontend/public/audio.mjs";

export function readWav(file) {
  const b = fs.readFileSync(file);
  let p = 12;
  while (b.toString("latin1", p, p + 4) !== "data") p += 8 + b.readUInt32LE(p + 4) + (b.readUInt32LE(p + 4) % 2);
  const n = Math.min(b.readUInt32LE(p + 4), b.length - p - 8) >> 1;
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = b.readInt16LE(p + 8 + 2 * i) / 32768;
  return x;
}

const [dir, out] = process.argv.slice(2);
const res = {};
for (const f of fs.readdirSync(dir).filter((f) => f.endsWith(".wav")).sort()) {
  const x = readWav(path.join(dir, f));
  const end = x.length / SR;
  const vad = detectSpeech(x);
  let windows = buildUtterances([], vad, end).utterances.flatMap((u) => u.windows);
  const speech = windows.length > 0;
  if (!speech) windows = acousticWindows(0, end, []); // the app would say "no speech"; the clip is kept and counted
  res[f.slice(0, -4)] = { seconds: end, speech, windows, loudness_db: utteranceProsody(x, vad, 0, end).rms_db };
}
fs.writeFileSync(out, JSON.stringify(res));
console.log(Object.keys(res).length, "recordings,", Object.values(res).filter((r) => !r.speech).length, "without detected speech");
