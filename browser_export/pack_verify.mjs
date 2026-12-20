// Load the browser pack the way the web app should: read a manifest, fetch each part, check its
// sha256, concatenate, open the model with onnxruntime-web 1.22.0 (WASM), run one input.
//   node pack_verify.mjs <pack_dir> <fixtures_dir> <out.json>
import * as ort from 'onnxruntime-web';
import { AutoTokenizer, env } from '@huggingface/transformers';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const [packDir, fixDir, outPath] = process.argv.slice(2);
ort.env.wasm.numThreads = 1;

async function loadModel(manifestName) {
  const m = JSON.parse(fs.readFileSync(path.join(packDir, manifestName), 'utf8'));
  const total = m.parts.reduce((s, p) => s + p.bytes, 0);
  const buf = new Uint8Array(total);
  let off = 0;
  for (const p of m.parts) {
    const b = fs.readFileSync(path.join(packDir, p.file));      // in the browser: await fetch(url).arrayBuffer()
    if (b.length !== p.bytes) throw new Error(`${p.file}: ${b.length} bytes, manifest says ${p.bytes}`);
    const h = createHash('sha256').update(b).digest('hex');   // in the browser: crypto.subtle.digest('SHA-256', b)
    if (h !== p.sha256) throw new Error(`${p.file}: sha256 mismatch`);
    buf.set(b, off); off += b.length;
  }
  return { m, buf, sha256: createHash('sha256').update(buf).digest('hex') };
}

function readWav(p) {
  const b = fs.readFileSync(p);
  let o = 12;
  while (o < b.length) {
    const id = b.toString('ascii', o, o + 4), size = b.readUInt32LE(o + 4);
    if (id === 'data') {
      const n = size / 2, out = new Float32Array(Math.max(n, 8000));
      for (let i = 0; i < n; i++) out[i] = b.readInt16LE(o + 8 + 2 * i) / 32768;
      return out;
    }
    o += 8 + size + (size % 2);
  }
}

const res = {};
const text = await loadModel('text.json');
const ts = await ort.InferenceSession.create(text.buf, { executionProviders: ['wasm'],
  extra: { session: { disable_quant_qdq: '1' } } });   // fold the int8 weights once, at load
env.allowRemoteModels = false; env.localModelPath = packDir;
const tok = await AutoTokenizer.from_pretrained('tokenizer');
const tfix = JSON.parse(fs.readFileSync(path.join(fixDir, 'expected', 'text.json'), 'utf8'));
res.text = { sha256: text.sha256, dims: text.m.dims, maxLength: text.m.maxLength, sentences: [] };
// Truncate the way the Python tokenizer does: keep the first maxLength - 1 tokens, then </s>.
// Transformers.js 3.8.1 `truncation: true` cuts the sequence after adding </s>, so a long sentence
// loses its closing </s> and the model sees different input.
function encode(text, maxLength) {
  const ids = Array.from(tok(text).input_ids.data, Number);
  return ids.length <= maxLength ? ids : ids.slice(0, maxLength - 1).concat([tok.sep_token_id ?? 2]);
}
for (const s of tfix.sentences) {
  const ids = encode(s.text, text.m.maxLength);
  const jsTrunc = Array.from(tok(s.text, { truncation: true, max_length: text.m.maxLength }).input_ids.data, Number);
  const out = await ts.run({ input_ids: new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
                             attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), [1, ids.length]) });
  const z = Array.from(out[ts.outputNames[0]].data);
  res.text.sentences.push({ text: s.text, ids_match_python: JSON.stringify(ids) === JSON.stringify(s.input_ids),
    builtin_truncation_matches_python: JSON.stringify(jsTrunc) === JSON.stringify(s.input_ids), n_tokens: ids.length, z });
}
await ts.release();
const voice = await loadModel('voice.json');
const vs = await ort.InferenceSession.create(voice.buf, { executionProviders: ['wasm'] });
res.voice = { sha256: voice.sha256, dims: voice.m.dims, clips: [] };
for (const f of fs.readdirSync(path.join(fixDir, 'audio')).filter(f => f.endsWith('.wav')).sort()) {
  const a = readWav(path.join(fixDir, 'audio', f));
  const n = Math.min(a.length, 160000);                       // first <=10 s window
  const x = a.slice(0, n);
  const out = await vs.run({ audio: new ort.Tensor('float32', x, [1, x.length]) });
  res.voice.clips.push({ file: f, samples: x.length, raw: Array.from(out[vs.outputNames[0]].data) });
}
fs.writeFileSync(outPath, JSON.stringify(res, null, 1));
console.log('text sha', text.sha256.slice(0, 16), 'tokenizer ids match:', res.text.sentences.filter(s => s.ids_match_python).length, '/', res.text.sentences.length);
console.log('voice sha', voice.sha256.slice(0, 16), 'clips', res.voice.clips.length);
