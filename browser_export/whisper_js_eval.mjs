// Transcribe LibriSpeech clips with Transformers.js 3.8.1 (the browser library, here on its
// Node backend) for several Whisper dtypes. Usage:
//   node whisper_js_eval.mjs <models_dir> <manifest.csv> <out.json> [threads]
import { pipeline, env } from '@huggingface/transformers';
import fs from 'node:fs';

const [modelsDir, manifestPath, outPath, threads = '4'] = process.argv.slice(2);
env.allowRemoteModels = false;
env.localModelPath = modelsDir;
env.backends.onnx.numThreads = Number(threads);
const MODEL = 'onnx-community/whisper-base.en_timestamped';

function readWav(path) {
  const b = fs.readFileSync(path);
  let o = 12;
  while (o < b.length) {
    const id = b.toString('ascii', o, o + 4), size = b.readUInt32LE(o + 4);
    if (id === 'data') {
      const n = size / 2, out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = b.readInt16LE(o + 8 + 2 * i) / 32768;
      return out;
    }
    o += 8 + size + (size % 2);
  }
  throw new Error('no data chunk');
}

const rows = fs.readFileSync(manifestPath, 'utf8').trim().split('\n').slice(1).map(l => {
  const [id, path] = l.split(',');
  return { id, path };
});
const configs = {
  fp32: { encoder_model: 'fp32', decoder_model_merged: 'fp32' },
  q8: { encoder_model: 'q8', decoder_model_merged: 'q8' },
  'fp32enc_q8dec': { encoder_model: 'fp32', decoder_model_merged: 'q8' },
  q4: { encoder_model: 'q4', decoder_model_merged: 'q4' },
  fp16: { encoder_model: 'fp16', decoder_model_merged: 'fp16' },
};
const result = {};
for (const [name, dtype] of Object.entries(configs)) {
  const t0 = performance.now();
  let asr;
  try {
    asr = await pipeline('automatic-speech-recognition', MODEL, { dtype, device: 'cpu',
      session_options: { intraOpNumThreads: Number(threads), interOpNumThreads: 1 } });
  } catch (e) { result[name] = { error: String(e) }; console.log(name, 'load failed', String(e)); continue; }
  const load_ms = performance.now() - t0;
  const out = {}; let audioS = 0, runMs = 0, wordTs = 0, badTs = 0;
  for (const r of rows) {
    const audio = readWav(r.path); audioS += audio.length / 16000;
    const t1 = performance.now();
    const res = await asr(audio, { return_timestamps: 'word', chunk_length_s: 30 });
    runMs += performance.now() - t1;
    const chunks = res.chunks || [];
    wordTs += chunks.length;
    let prev = -1;
    for (const c of chunks) {
      const [s, e] = c.timestamp;
      if (!(s >= prev - 1e-3 && (e === null || e >= s) && s <= audio.length / 16000 + 0.5)) badTs++;
      prev = s;
    }
    out[r.id] = { text: res.text, words: chunks.slice(0, 3) };
  }
  // segment-level timestamps once, to confirm they work too
  const seg = await asr(readWav(rows[0].path), { return_timestamps: true });
  result[name] = { dtype, load_ms, run_ms: runMs, audio_seconds: audioS, rtf: runMs / 1000 / audioS,
                   word_timestamps: wordTs, bad_word_timestamps: badTs,
                   segment_timestamps_example: seg.chunks, transcripts: out };
  console.log(name, 'load', Math.round(load_ms), 'ms  RTF', (runMs / 1000 / audioS).toFixed(3), ' words', wordTs, ' bad ts', badTs);
  await asr.dispose?.();
}
fs.writeFileSync(outPath, JSON.stringify(result, null, 1));
