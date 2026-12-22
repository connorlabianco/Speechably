// Does the tone fit the words? Each channel is read as unhappy, neutral or happy. The voice's three
// probabilities come from the voice model's own tone output, the words' from a small logistic model on
// the text scores (public/tone.json). One score says how far they point in opposite directions:
//   score = -(voice happy - voice unhappy) * (words happy - words unhappy)      from -1 to 1
// Large and positive: they disagree. Large and negative: they agree. Near zero: at least one is
// neutral or undecided, and the line is not flagged.
export const TONES = ["unhappy", "neutral", "happy"];
const round = (x, d = 4) => Math.round(x * 10 ** d) / 10 ** d;
const lean = (t) => t.happy - t.unhappy;

export function wordTone(z, c) {
  const x = c.words.dims.map((d, i) => (z[d] - c.words.mean[i]) / c.words.sd[i]);
  const logit = c.words.intercept.map((b, k) => b + x.reduce((s, v, i) => s + v * c.words.coef[i][k], 0));
  const top = Math.max(...logit);
  const e = logit.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return Object.fromEntries(TONES.map((k, i) => [k, round(e[i] / sum)]));
}

export const TONE_MESSAGES = {
  sour_on_positive: "Your words sound positive, but your voice may not. Lift the phrase that carries the good news.",
  upbeat_on_serious: "Your words are serious, but your voice may sound upbeat. Slow down and let the point land.",
};

// Adds outcome ("mismatch", "match", "neutral" or "unsure"), strength ("strong" or "possible") and
// rank (0 = strongest) to rows already fused. A row missing either channel gets no outcome.
export function judge(rows, c) {
  const out = rows.map((r) => {
    const { outcome, strength, rank, mismatch_score, ...rest } = r;
    if (!r.tone || !r.word_tone) return rest;
    const score = round(-lean(r.tone) * lean(r.word_tone)) + 0;
    const weak = (r.voice_reliability ?? 1) < c.min_reliability || (r.n_words ?? 0) < c.min_words;
    const row = { ...rest, mismatch_score: score, conflict: null };
    if (weak) return { ...row, outcome: "unsure" };
    if (score >= c.mismatch) {
      const type = lean(r.word_tone) > 0 ? "sour_on_positive" : "upbeat_on_serious";
      return {
        ...row,
        outcome: "mismatch",
        strength: score >= c.strong ? "strong" : "possible",
        conflict: { type, message: TONE_MESSAGES[type] },
      };
    }
    if (score <= -c.match) return { ...row, outcome: "match" };
    const neutral = r.tone.neutral >= r.tone.happy && r.tone.neutral >= r.tone.unhappy;
    return { ...row, outcome: neutral ? "neutral" : "unsure" };
  });
  return rank(out);
}
// Numbers the flags from strongest to weakest, so the page can show the first few.
export function rank(rows) {
  rows
    .filter((r) => r.outcome === "mismatch")
    .sort((a, b) => b.mismatch_score - a.mismatch_score || a.start - b.start)
    .forEach((r, i) => {
      r.rank = i;
    });
  return rows;
}
