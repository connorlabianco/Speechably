import sample from "../sample.json";
const pad = (n) => String(n).padStart(2, "0");
export const format = (t) => Math.floor(t / 60) + ":" + pad(Math.floor(t % 60));
export const count = (s) => s.trim().split(/\s+/).filter(Boolean).length;
export const pace = (r) =>
  Math.round((count(r.text) * 60) / Math.max(0.1, r.end - r.start));
export const locate = (rows, t) =>
  rows.findIndex((r) => r.start <= t && r.end > t);
const stamp = (t) => {
  const ms = Math.round(t * 1000);
  return (
    [
      Math.floor(ms / 3600000),
      Math.floor(ms / 60000) % 60,
      Math.floor(ms / 1000) % 60,
    ]
      .map(pad)
      .join(":") +
    "," +
    String(ms % 1000).padStart(3, "0")
  );
};
export const subtitles = (rows) =>
  rows
    .map((r, i) =>
      [i + 1, stamp(r.start) + " --> " + stamp(r.end), r.text, ""].join("\n"),
    )
    .join("\n");
export const flag = (r) =>
  r.status === "incongruent"
    ? "Tone mismatch"
    : pace(r) > 180
      ? "Fast pace"
      : r.status === "uncertain"
        ? "Uncertain"
        : r.status === "voice_adds"
          ? "Expressive"
          : r.status === "congruent"
            ? "Matched"
            : "Pace only";
export const flagged = (r) =>
  ["Tone mismatch", "Fast pace", "Uncertain"].includes(flag(r));
export function normalize(a) {
  const rows = a.affect?.utterances?.length
    ? a.affect.utterances
    : a.transcription_data || [];
  if (!rows.length) throw Error("No speech detected. Try a clearer recording.");
  return {
    rows,
    duration: a.duration || rows.at(-1).end,
    name: a.filename || "Recording",
    summary: a.gemini_analysis?.summary,
    warnings: a.affect?.warnings || [],
    date: a.created_at || new Date().toISOString(),
    engine: a.engine || "Server",
  };
}
const score = (valence, arousal, dominance) => ({
  valence,
  arousal,
  dominance,
});
export const demo = normalize({
  filename: "Product launch pitch",
  engine: "Illustrative sample",
  transcription_data: sample.map((r, i) => ({
    ...r,
    voice: score(
      [0.66, 0.52, 0.28, 0.63, 0.7, 0.61, 0.71][i],
      [0.52, 0.48, 0.19, 0.59, 0.83, 0.57, 0.7][i],
      0.6,
    ),
    words: score(
      [0.61, 0.48, 0.87, 0.68, 0.72, 0.64, 0.76][i],
      [0.55, 0.5, 0.85, 0.64, 0.7, 0.63, 0.75][i],
      0.64,
    ),
    status: i === 2 ? "incongruent" : "congruent",
    conflict:
      i === 2
        ? {
            message:
              "Your words sound excited, but your voice drops in energy. Try lifting your pitch on “thrilled” and pause before naming the product.",
          }
        : null,
  })),
});
export function note(r) {
  if (r.conflict) return r.conflict.message;
  if (pace(r) > 180)
    return "Pause before your most important number or phrase. Give listeners a moment to take it in.";
  if (r.status === "uncertain")
    return "There is too little evidence to judge tone here. Listen to the surrounding sentences before changing your delivery.";
  if (pace(r) < 100)
    return "Listen for a long pause. If it feels accidental, connect the two thoughts and try the line again.";
  if (r.status === "congruent")
    return "Your tone fits the words here. Keep this rhythm and give the last word room to land.";
  return "Emphasize one key word, then listen for a natural pause at the end of this thought.";
}
export function download(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([text], { type: "text/plain;charset=utf-8" }),
  );
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
