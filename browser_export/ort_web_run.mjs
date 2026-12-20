// Run an exported model with onnxruntime-web 1.22.0 (the browser runtime, WASM backend) under Node.
// Same WASM binaries and kernels a browser uses; WebGPU is not available here.
//   node ort_web_run.mjs voice <model.onnx> <inputs.json> <threads> <out.json>
//   node ort_web_run.mjs text  <model.onnx> <inputs.json> <threads> <out.json> <tokenizer_dir>
// inputs.json: voice -> {"wavs": [paths], "repeat": n}; text -> {"sentences": [...], "repeat": n}
import * as ort from 'onnxruntime-web';
import fs from 'node:fs';
import path from 'node:path';

const [kind, modelPath, inputsPath, threads, outPath, tokDir] = process.argv.slice(2);
ort.env.wasm.numThreads = Number(threads);
ort.env.logLevel = 'error';
const inputs = JSON.parse(fs.readFileSync(inputsPath, 'utf8'));
let peakRss = 0;
const tick = setInterval(() => { peakRss = Math.max(peakRss, process.memoryUsage().rss); }, 20);

function readWav(p) {          // 16-bit PCM or 32-bit float mono WAV at 16 kHz
  const b = fs.readFileSync(p);
  let o = 12, fmt = 1;
  while (o < b.length) {
    const id = b.toString('ascii', o, o + 4), size = b.readUInt32LE(o + 4);
    if (id === 'fmt ') fmt = b.readUInt16LE(o + 8);
    if (id === 'data') {
      const n = fmt === 3 ? size / 4 : size / 2, out = new Float32Array(Math.max(n, 8000));   // pad to 0.5 s like the app
      for (let i = 0; i < n; i++) out[i] = fmt === 3 ? b.readFloatLE(o + 8 + 4 * i) : b.readInt16LE(o + 8 + 2 * i) / 32768;
      return out;
    }
    o += 8 + size + (size % 2);
  }
  throw new Error('no data chunk');
}

const result = { kind, model: path.basename(modelPath), bytes: fs.statSync(modelPath).size,
                 ort_web: ort.env.versions?.web ?? 'unknown', threads: Number(threads), items: [] };
try {
  const t0 = performance.now();
  const sess = await ort.InferenceSession.create(fs.readFileSync(modelPath), {
    executionProviders: ['wasm'], graphOptimizationLevel: 'all',
    extra: { session: { disable_quant_qdq: '1' } } });   // fold int8 weight-only QDQ at load
  result.init_ms = performance.now() - t0;
  result.inputs = sess.inputNames; result.outputs = sess.outputNames;
  let feedsList = [];
  if (kind === 'voice') {
    feedsList = inputs.wavs.map(w => {
      const a = readWav(w);
      return { name: path.basename(w), n: a.length, feeds: { audio: new ort.Tensor('float32', a, [1, a.length]) } };
    });
  } else {
    const { AutoTokenizer, env } = await import('@huggingface/transformers');
    env.allowRemoteModels = false; env.localModelPath = path.dirname(tokDir);
    const tok = await AutoTokenizer.from_pretrained(path.basename(tokDir));
    feedsList = inputs.sentences.map(s => {
      const e = tok(s, { truncation: true, max_length: inputs.max_length ?? 128 });
      const ids = Array.from(e.input_ids.data, Number);
      return { name: s.slice(0, 40), n: ids.length, ids,
               feeds: { input_ids: new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
                        attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), [1, ids.length]) } };
    });
  }
  for (const f of feedsList) {
    const times = []; let y;
    for (let r = 0; r < (inputs.repeat ?? 1); r++) {
      const t1 = performance.now();
      const out = await sess.run(f.feeds);
      times.push(performance.now() - t1);
      y = Array.from(out[sess.outputNames[0]].data);
    }
    result.items.push({ name: f.name, length: f.n, ids: f.ids, output: y, first_ms: times[0],
                        warm_ms: times.length > 1 ? times.slice(1).sort((a, b) => a - b)[Math.floor((times.length - 1) / 2)] : null });
  }
  result.sequences = {};
  for (const [name, paths] of Object.entries(inputs.sequences ?? {})) {
    const wins = paths.map(p => { const a = readWav(p); return { audio: new ort.Tensor('float32', a, [1, a.length]) }; });
    const t1 = performance.now();
    for (const w of wins) await sess.run(w);
    result.sequences[name] = { windows: wins.length, total_ms: performance.now() - t1 };
  }
  await sess.release();
} catch (e) {
  result.error = String(e && e.message ? e.message : e).slice(0, 2000);
}
clearInterval(tick);
result.peak_rss_mb = peakRss / 2 ** 20;
fs.writeFileSync(outPath, JSON.stringify(result));
console.log(kind, result.model, 'threads', threads, result.error ? 'ERROR ' + result.error.slice(0, 300)
  : `init ${Math.round(result.init_ms)} ms, items ${result.items.length}, peak RSS ${Math.round(result.peak_rss_mb)} MB`);
