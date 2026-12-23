import sample from "../sample.json";
const pad = (n) => String(n).padStart(2, "0");
export const format = (t) => Math.floor(t / 60) + ":" + pad(Math.floor(t % 60));
export const count = (s) => s.trim().split(/\s+/).filter(Boolean).length;
export const pace = (r) =>
  Math.round((count(r.text) * 60) / Math.max(0.1, r.end - r.start));
// Pace belongs to a stretch of speech, not to one line: short lines have no pauses in them, and a small
// timing error doubles their pace. The limits come from 846 TED talks (scripts/pace_reference.py).
export const FAST = 225,
  SLOW = 110;
const STRETCH = 15,
  GAP = 3;
export function paced(rows) {
  return rows.map((r, i) => {
    let from = i,
      to = i;
    const middle = (r.start + r.end) / 2;
    while (rows[to].end - rows[from].start < STRETCH) {
      const before = from > 0 && rows[from].start - rows[from - 1].end < GAP,
        after = to < rows.length - 1 && rows[to + 1].start - rows[to].end < GAP;
      if (!before && !after) break;
      if (before && (!after || middle - rows[from].start <= rows[to].end - middle)) from--;
      else to++;
    }
    const seconds = rows[to].end - rows[from].start;
    if (seconds < STRETCH) return { ...r, around: null, fast: false };
    const words = rows.slice(from, to + 1).reduce((s, x) => s + count(x.text), 0),
      around = Math.round((words * 60) / seconds);
    return { ...r, around, fast: around > FAST, stretch: { seconds, words } };
  });
}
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
export const MODEL = "tone-1"; // the version in public/tone.json
export const SHOWN = 3; // tone flags shown at first; the rest are behind "Show more"
const OUTCOMES = { match: "Matched", neutral: "Neutral voice", unsure: "Can't tell" };
// Reviews saved by an earlier version carry only a status.
const LEGACY = { incongruent: "Tone mismatch", uncertain: "Uncertain", voice_adds: "Expressive", congruent: "Matched" };
export const flag = (r) =>
  r.outcome === "mismatch"
    ? r.strength === "strong"
      ? "Strong mismatch"
      : "Possible mismatch"
    : !r.outcome && r.status === "incongruent"
      ? "Tone mismatch"
      : OUTCOMES[r.outcome] || LEGACY[r.status] || "Pace only";
export const extra = (r) => r.outcome === "mismatch" && r.rank >= SHOWN;
export const flagged = (r) =>
  r.fast || (!extra(r) && ["Strong mismatch", "Possible mismatch", "Tone mismatch", "Uncertain"].includes(flag(r)));
// About the stretch around a line, next to the advice on tone and never in place of it.
export const paceNote = (r) =>
  r.fast
    ? "This part runs at about " + r.around + " words a minute. Only about 1 in 20 stretches of a TED talk are that fast. Pause before the point that matters most."
    : r.around && r.around < SLOW
      ? "This part is slow, about " + r.around + " words a minute. If that is not on purpose, shorten the pauses."
      : null;
// Bar lengths, 0 to 1. Positivity comes from the same scores as the label, so the two always agree.
export const level = (r, channel, dim) => {
  const tone = channel === "voice" ? r.tone : r.word_tone;
  if (dim === "valence" && tone) return 0.5 + 0.5 * (tone.happy - tone.unhappy);
  return r[channel]?.[dim];
};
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
    version: a.version,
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
    outcome: ["match", "neutral", "mismatch", "match", "match", "match", "match"][i],
    ...(i === 2 && { strength: "strong", rank: 0 }),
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
  if (r.conflict)
    return r.strength === "possible"
      ? r.conflict.message + " This is a weaker signal, so trust your ear."
      : r.conflict.message;
  if (r.outcome === "unsure" || (!r.outcome && r.status === "uncertain"))
    return "There is too little evidence to judge tone here. Listen to the surrounding sentences before changing your delivery.";
  if (r.outcome === "neutral") {
    const lean = r.word_tone ? r.word_tone.happy - r.word_tone.unhappy : 0;
    if (lean >= 0.5)
      return "Your words are positive, but your voice sounds neutral. If you mean it, let the good news lift your voice.";
    if (lean <= -0.5)
      return "Your words are serious and your voice sounds even. That can work. Slow down if you want the weight to land.";
    return "Your voice sounds neutral here. That suits a plain statement. If this line matters, stress the one word people should remember.";
  }
  if (r.outcome === "match" || (!r.outcome && r.status === "congruent"))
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
