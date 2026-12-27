// Whisper sometimes gets stuck and repeats itself. Looping text squeezes far better than speech does, so faster-whisper
// rejects a decoded piece whose zlib ratio is above 2.4. It checks pieces of at most 30 s. The ratio grows with length:
// a whole talk passes 2.4 without any loop, so the check here also runs on 30 s pieces.
const LIMIT = 2.4;
const PIECE = 30;

export async function squeeze(text) {
  const raw = new TextEncoder().encode(text.trim());
  if (!raw.length || typeof CompressionStream === "undefined") return 0;
  const zipped = await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate"))).arrayBuffer();
  return raw.length / zipped.byteLength;
}

// Whisper words -> start times (s) of the 30 s pieces that look like a loop.
export async function repeatedParts(words) {
  const pieces = new Map();
  for (const w of words || []) {
    const at = Math.floor((w.timestamp?.[0] ?? 0) / PIECE) * PIECE;
    pieces.set(at, (pieces.get(at) || "") + (w.text || ""));
  }
  const out = [];
  for (const [at, text] of pieces) if ((await squeeze(text)) > LIMIT) out.push(at);
  return out;
}

export const repeatWarning = (parts) =>
  "The transcript may repeat itself around " +
  parts.map((s) => Math.floor(s / 60) + ":" + String(Math.round(s % 60)).padStart(2, "0")).join(", ") +
  ". Check those lines against the recording.";
