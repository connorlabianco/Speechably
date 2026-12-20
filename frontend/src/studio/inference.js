// Voice model choice. "fast" is the distilled WavLM-base-plus (voice stage ~2.7x faster, 106 MiB);
// "standard" is WavLM-large, which matches the Python server most closely. "auto" picks fast on
// devices with little memory or few cores.
const CHOICE = "speechably.voiceModel";
export function voiceChoice() {
  try {
    return localStorage.getItem(CHOICE) || "auto";
  } catch {
    return "auto";
  }
}
export function setVoiceChoice(value) {
  try {
    localStorage.setItem(CHOICE, value);
  } catch {}
}
export function fastVoice(choice = voiceChoice()) {
  if (choice !== "auto") return choice === "fast";
  return (navigator.deviceMemory ?? 8) <= 4 || (navigator.hardwareConcurrency ?? 8) <= 4;
}

// Background download: Whisper's files into Transformers.js's own cache (online only), then the model
// pack parts, each checked against its SHA-256 and kept in the Cache API store the worker reads.
// Started when the studio opens, so it overlaps with choosing a file; the pack download also
// overlaps with transcription, since only the second worker needs it.
const WHISPER = "https://huggingface.co/onnx-community/whisper-base.en_timestamped/resolve/fa239a41836c3305f6beec180e5940f3823ff5b8/";
const WHISPER_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
  "tokenizer_config.json", "onnx/encoder_model_quantized.onnx", "onnx/decoder_model_merged_quantized.onnx"];
const warming = {};
let listener;
const hex = (b) => Array.from(new Uint8Array(b), (v) => v.toString(16).padStart(2, "0")).join("");
async function json(url) {
  const r = await fetch(url);
  return r.ok && r.headers.get("Content-Type")?.includes("json") ? r.json() : null;
}
async function whisperFiles(offline) {
  if (offline) return;
  const hub = await caches.open("transformers-cache");
  for (const [i, file] of WHISPER_FILES.entries()) {
    if (!(await hub.match(WHISPER + file))) {
      const r = await fetch(WHISPER + file);
      if (r.ok) await hub.put(WHISPER + file, r).catch(() => {});
    }
    listener?.("Downloading Whisper · " + Math.round(((i + 1) / WHISPER_FILES.length) * 100) + "%");
  }
}
async function packFiles(fast) {
  const packs = (await Promise.all(["/models/text.json", fast ? "/models/voice-fast.json" : "/models/voice.json"].map(json)))
    .filter((m) => m?.parts?.length);
  const store = await caches.open("speechably-v1");
  const parts = packs.flatMap((m) => m.parts);
  const total = parts.reduce((n, p) => n + p.bytes, 0);
  let done = 0;
  for (const part of parts) {
    const url = "/models/" + part.file;
    if (!(await store.match(url))) {
      const data = await (await fetch(url)).arrayBuffer();
      if (data.byteLength === part.bytes && hex(await crypto.subtle.digest("SHA-256", data)) === part.sha256)
        await store.put(url, new Response(data)).catch(() => {});
    }
    done += part.bytes;
    listener?.("Downloading voice and text models · " + Math.round((done / total) * 100) + "%");
  }
}
export function prefetch({ fast = fastVoice(), offline = false } = {}) {
  const key = fast + "/" + offline;
  if (!warming[key]) {
    const usable = !navigator.connection?.saveData && typeof caches !== "undefined";
    const whisper = usable ? whisperFiles(offline).catch(() => {}) : Promise.resolve();
    const packs = usable ? whisper.then(() => packFiles(fast)).catch(() => {}) : Promise.resolve();
    warming[key] = { whisper, packs };
  }
  return warming[key];
}

// 16-bit mono WAV of the decoded audio, kept for playback in the review. Seeking in a WAV never
// depends on how the original was muxed (camera MP4s and recorder WebMs can play but fail to seek).
export function wav(samples, rate = 16000) {
  const out = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at, s) => [...s].forEach((c, i) => out.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  out.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  out.setUint32(16, 16, true);
  out.setUint16(20, 1, true);
  out.setUint16(22, 1, true);
  out.setUint32(24, rate, true);
  out.setUint32(28, rate * 2, true);
  out.setUint16(32, 2, true);
  out.setUint16(34, 16, true);
  text(36, "data");
  out.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++)
    out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([out], { type: "audio/wav" });
}

export async function run(file, update, rows, signal, { fast = fastVoice(), offline = false } = {}) {
  let buffer;
  if (file) {
    update("Decoding audio");
    const ctx = new OfflineAudioContext(1, 1, 16000);
    let audio;
    try {
      audio = await ctx.decodeAudioData(await file.arrayBuffer());
    } catch {
      throw Error("Cannot decode this recording. Try a WAV or MP3 file.");
    }
    if (audio.duration > 900 || audio.duration < 0.5)
      throw Error("Choose a recording between half a second and 15 minutes.");
    buffer = new Float32Array(audio.length);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const channel = audio.getChannelData(c);
      for (let i = 0; i < buffer.length; i++)
        buffer[i] += channel[i] / audio.numberOfChannels;
    }
  }
  signal?.throwIfAborted();
  // One worker per phase: Whisper's runtime keeps its WebAssembly memory until its worker exits, so
  // transcribing in its own worker and ending it before the voice and text models load lowers the
  // peak memory of an analysis.
  if (buffer) {
    const playback = wav(buffer);
    // Wait for a download in progress rather than fetch the same files twice: Whisper before the
    // first worker, the pack before the second (it keeps downloading while Whisper transcribes).
    const ready = prefetch({ fast, offline });
    listener = update;
    try {
      await ready.whisper;
      signal?.throwIfAborted();
      listener = null; // the transcription worker reports its own progress meanwhile
      const heard = await phase({ buffer: buffer.slice(), transcribeOnly: true }, update, signal);
      signal?.throwIfAborted();
      listener = update;
      await ready.packs;
      signal?.throwIfAborted();
      const scored = await phase({ buffer, rows: heard.rows, fast }, update, signal);
      return {
        ...scored,
        device: heard.device,
        timings: { ...heard.timings, ...scored.timings },
        elapsedMs: heard.elapsedMs + scored.elapsedMs,
        playback,
      };
    } finally {
      listener = null;
    }
  }
  return phase({ rows }, update, signal);
}

function phase(input, update, signal) {
  let worker;
  return new Promise((resolve, reject) => {
    signal?.addEventListener(
      "abort",
      () => {
        worker?.terminate();
        reject(Error("Analysis canceled."));
      },
      { once: true },
    );
    function start(message) {
      worker = new Worker("/inference.js", { type: "module" });
      worker.onerror = () => {
        worker.terminate();
        reject(
          Error(
            "Local inference failed. Check your available memory and connection.",
          ),
        );
      };
      worker.onmessage = ({ data }) => {
        if (data.retryCPU && !message.forceCPU) {
          worker.terminate();
          update("Switching to CPU");
          start({ ...message, buffer: data.buffer, forceCPU: true });
        } else if (data.message) update(data.message);
        else {
          worker.terminate();
          if (data.error) reject(Error(data.error));
          else resolve(data);
        }
      };
      worker.postMessage(message, message.buffer ? [message.buffer.buffer] : []);
    }
    start(input);
  });
}
