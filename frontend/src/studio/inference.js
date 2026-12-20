export async function run(file, update, rows, signal) {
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
    const heard = await phase({ buffer: buffer.slice(), transcribeOnly: true }, update, signal);
    signal?.throwIfAborted();
    const scored = await phase({ buffer, rows: heard.rows }, update, signal);
    return {
      ...scored,
      device: heard.device,
      timings: { ...heard.timings, ...scored.timings },
      elapsedMs: heard.elapsedMs + scored.elapsedMs,
    };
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
