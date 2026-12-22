import { pipeline, AutoTokenizer, env } from "./transformers.min.js";
import { fuse } from "./fusion.mjs";
import { judge, rank, wordTone } from "./tone.mjs";
import { scoreAudio, encodeText, wordsFromZ, wordCount, wordsToRows } from "./scoring.mjs";
import { detectSpeech } from "./audio.mjs";
// WASM threads need cross-origin isolation (COOP/COEP headers); without it ORT runs on one thread.
const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
env.backends.onnx.wasm.wasmPaths = {
  wasm: new URL("/transformers.wasm", self.location).href,
};
env.backends.onnx.wasm.numThreads = threads;
env.allowLocalModels = false;
const progress = (message) => postMessage({ message });
const get = async (path) => {
  const r = await fetch(path);
  return r.ok && r.headers.get("Content-Type")?.includes("json")
    ? r.json()
    : null;
};
const hex = (b) =>
  Array.from(new Uint8Array(b), (v) => v.toString(16).padStart(2, "0")).join(
    "",
  );
async function session(ort, model, name, options = {}) {
  const bytes = new Uint8Array(model.parts.reduce((n, p) => n + p.bytes, 0));
  let offset = 0;
  const cache = await caches.open("speechably-v1").catch(() => null);
  for (const part of model.parts) {
    progress(
      "Loading " +
        name +
        " · " +
        Math.round((offset / bytes.length) * 100) +
        "%",
    );
    const url = "/models/" + part.file;
    let r = await cache?.match(url),
      fresh = !r;
    if (!r) r = await fetch(url);
    const data = await r.arrayBuffer();
    if (
      data.byteLength !== part.bytes ||
      hex(await crypto.subtle.digest("SHA-256", data)) !== part.sha256
    ) {
      await cache?.delete(url);
      throw Error("Model verification failed. Check " + part.file);
    }
    bytes.set(new Uint8Array(data), offset);
    offset += part.bytes;
    if (fresh) await cache?.put(url, new Response(data)).catch(() => {});
  }
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], ...options });
}
// The text graph stores int8 weights behind DequantizeLinear. Folding them to float at load makes each
// sentence ~2-3x faster in WASM but doubles memory (measured 1.1 GB vs 0.57 GB), so skip it on small devices.
const lowMemory = () => (navigator.deviceMemory ?? 8) <= 4;
const textOptions = () => (lowMemory() ? {} : { extra: { session: { disable_quant_qdq: "1" } } });
// Whisper runs on WASM only. The 8-bit Whisper graphs on WebGPU produced a looping string of
// unrelated tokens on a real desktop GPU (Chrome, Windows), while WASM transcribes correctly;
// every accuracy and speed figure in docs/STUDIO.md is measured on WASM.
// Text that gzip shrinks more than 2.4x is a decoding loop (the threshold faster-whisper uses).
async function looping(text) {
  if (text.length < 200 || typeof CompressionStream === "undefined") return false;
  const raw = new TextEncoder().encode(text);
  const zipped = await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer();
  return raw.length / zipped.byteLength > 2.4;
}

async function transcribe(x, forceCPU) {
  const offline = (await get("/api/auth-config"))?.offline;
  env.allowLocalModels = !!offline;
  env.allowRemoteModels = !offline;
  env.localModelPath = "/models/";
  // The timestamped export returns cross-attentions, so word times come from alignment. Segment
  // timestamp decoding with this checkpoint returned no text on 26 of 60 test recordings.
  const model = offline ? "whisper" : "onnx-community/whisper-base.en_timestamped";
  const options = {
    revision: "fa239a41836c3305f6beec180e5940f3823ff5b8",
    dtype: "q8",
    progress_callback: (p) => {
      if (p.status === "progress")
        progress(
          "Whisper · " +
            p.file.split("/").pop() +
            " · " +
            Math.round(p.progress) +
            "%",
        );
    },
  };
  let pipe,
    output,
    device = "wasm";
  const run = async (d) => {
    pipe = await pipeline("automatic-speech-recognition", model, {
      ...options,
      device: d,
    });
    progress("Transcribing in this browser · " + d);
    const words = await pipe(x, {
      chunk_length_s: 30,
      stride_length_s: 5,
      return_timestamps: "word",
    });
    if (words.chunks?.length && !(await looping(words.text))) return words;
    // Greedy decoding occasionally returns nothing, or loops, on a clip with speech in it. One retry
    // decodes it differently: without chunking up to 30 s, with a shorter window beyond that.
    const again = await pipe(x, x.length > 30 * 16000
      ? { chunk_length_s: 20, stride_length_s: 4, return_timestamps: "word" }
      : { return_timestamps: "word" });
    if (await looping(again.text))
      throw Error("Transcription failed: the speech model repeated itself. Try a shorter or clearer recording.");
    return again;
  };
  output = await run("wasm");
  await pipe.dispose();
  const rows = wordsToRows(output.chunks, x.length / 16000);
  if (!rows.length)
    throw Error("No speech detected. Check the recording and try again.");
  return { rows, device };
}
async function analyze({ buffer, rows, forceCPU, transcribeOnly }) {
  const [text, voice, c, tones] = await Promise.all(
    ["/models/text.json", "/models/voice.json", "/calibration.json", "/tone.json"].map(get),
  );
  let device = "saved audio scores";
  const timings = {};
  const lap = async (name, fn) => {
    const t = performance.now();
    try {
      return await fn();
    } finally {
      timings[name] = Math.round(performance.now() - t);
    }
  };
  if (buffer) {
    // Same check as the server before transcription (segmentation.detect_speech).
    if (!detectSpeech(buffer).speech.some(Boolean))
      throw Error("No speech was detected in this recording.");
    // A supplied transcript (a corrected one, or the transcribing worker's) is scored against the
    // audio as is; an empty one means Whisper heard no words, and the voice is scored on its own.
    if (Array.isArray(rows)) device = "supplied transcript";
    else ({ rows, device } = await lap("transcribe_ms", () => transcribe(buffer, forceCPU)));
    if (transcribeOnly) return { rows, device, timings };
  }
  const duration = buffer?.length / 16000;
  const partial = (warning) => ({
    rows: rank(rows.map((r) =>
      r.edited
        ? {
            ...r,
            status: "single_channel",
            words: null,
            conflict: null,
            p_incongruent: null,
            residual_z: null,
            word_tone: null,
            mismatch_score: null,
            outcome: null,
            strength: null,
            rank: null,
          }
        : { ...r },
    )),
    warnings: [warning],
    device,
    duration,
    timings,
  });
  if (
    !text ||
    (!voice && buffer) ||
    (!buffer && rows.some((r) => !r.voice_raw))
  )
    return partial(
      "Tone comparison unavailable. Transcript and pace are available. Install the full model pack to compare voice and words.",
    );
  try {
    const ort = await import("./ort.all.min.mjs");
    ort.env.wasm.numThreads = threads;
    // ORT Web 1.22 loads a JS glue module next to the .wasm; both must be served.
    ort.env.wasm.wasmPaths = {
      mjs: new URL("/ort-wasm-simd-threaded.jsep.mjs", self.location).href,
      wasm: new URL("/ort-wasm-simd-threaded.jsep.wasm", self.location).href,
    };
    const tensor = (ids) =>
      new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
    let records = rows;
    if (buffer) {
      // Same steps as pipeline.analyze_upload: VAD, transcript rows snapped to pauses, <= 10 s
      // acoustic windows, prosody for reliability. Voice first, then free it before the text model.
      const net = await lap("voice_load_ms", () => session(ort, voice, "WavLM"));
      const t = performance.now();
      ({ records } = await scoreAudio({
        audio: buffer,
        rows,
        voiceDims: voice.dims,
        runVoice: async (x) => {
          const y = await net.run({ audio: new ort.Tensor("float32", x, [1, x.length]) });
          return { vad: Array.from(y.vad.data), tone: y.tone && Array.from(y.tone.data) };
        },
        progress,
      }));
      timings.voice_ms = Math.round(performance.now() - t);
      await net.release();
    }
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    env.localModelPath = "/models/";
    const tok = await AutoTokenizer.from_pretrained("tokenizer");
    const net = await lap("text_load_ms", () => session(ort, text, "RoBERTa", textOptions()));
    const t = performance.now();
    for (const [i, r] of records.entries()) {
      if (!buffer && !r.edited && r.words) continue;
      if (buffer && !wordCount(r.text)) continue; // no transcript for this unit: voice only
      progress("Reading the words · " + (i + 1) + " / " + records.length);
      const ids = encodeText(tok, r.text.trim() || ".", text.maxLength);
      const { vad } = await net.run({ input_ids: tensor(ids), attention_mask: tensor(ids.map(() => 1)) });
      r.n_words = wordCount(r.text);
      const z = Array.from(vad.data);
      r.words = wordsFromZ(z, text.dims, r.text);
      r.word_tone = wordTone(Object.fromEntries(text.dims.map((d, i) => [d, z[i]])), tones);
    }
    timings.text_ms = Math.round(performance.now() - t);
    await net.release();
    rows = records;
    return { rows: judge(fuse(rows, c), tones), device, duration, timings, threads, version: tones.version };
  } catch (e) {
    return partial("Tone analysis failed. " + e.message);
  }
}
self.onmessage = async (e) => {
  try {
    const t = performance.now();
    postMessage({
      ...(await analyze(e.data)),
      elapsedMs: Math.round(performance.now() - t),
    });
  } catch (error) {
    postMessage({ error: error.message || "Analysis failed." });
  }
};
