// Search over short texts, for the coach. Runs in the browser, no server.
const STOP = new Set(
  "a an and are as at be been but by can could did do does for from had has have how i if in into is it its may me more my no not of on or our should so than that the their them then there these they this to too was we were what when which who why will with would you your am get".split(
    " ",
  ),
);
export function terms(text) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) || [])
    .filter((w) => w.length > 1 && !STOP.has(w))
    .map((w) =>
      w.length < 5
        ? w.replace(/([a-z]{3})s$/, "$1")
        : w
            .replace(/ies$/, "y")
            .replace(/(ss|sh|ch|x)es$/, "$1")
            .replace(/([^s])s$/, "$1")
            .replace(/(.{3})ing$/, "$1")
            .replace(/(.{3})ed$/, "$1")
            .replace(/(.{3})ly$/, "$1")
            .replace(/([bdgmnprt])\1$/, "$1")
            .replace(/(.{3})e$/, "$1"),
    );
}
// Okapi BM25 with the usual constants.
export function keywordIndex(texts, k1 = 1.2, b = 0.75) {
  const docs = texts.map((t) => {
    const count = new Map();
    for (const w of terms(t)) count.set(w, (count.get(w) || 0) + 1);
    return { count, size: [...count.values()].reduce((x, y) => x + y, 0) };
  });
  const mean = docs.reduce((s, d) => s + d.size, 0) / (docs.length || 1) || 1;
  const df = new Map();
  for (const d of docs)
    for (const w of d.count.keys()) df.set(w, (df.get(w) || 0) + 1);
  return (query) => {
    const words = new Set(terms(query));
    return docs.map((d) => {
      let score = 0;
      for (const w of words) {
        const n = d.count.get(w);
        if (!n) continue;
        const idf = Math.log(
          1 + (docs.length - df.get(w) + 0.5) / (df.get(w) + 0.5),
        );
        score +=
          (idf * n * (k1 + 1)) / (n + k1 * (1 - b + (b * d.size) / mean));
      }
      return score;
    });
  };
}
// Vectors are already length 1, so the dot product is the cosine.
export const similarity = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
export const order = (scores) =>
  scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
// Reciprocal rank fusion of several score lists.
export function fuse(lists, k = 60) {
  const out = Array(lists[0].length).fill(0);
  for (const scores of lists)
    order(scores).forEach((i, rank) => {
      out[i] += 1 / (k + rank + 1);
    });
  return out;
}
export const pick = (scores, threshold, limit = 3) =>
  order(scores)
    .filter((i) => scores[i] >= threshold)
    .slice(0, limit);
export const noteText = (n) =>
  [n.topic, n.title, n.finding, n.tip].join(". ").replace(/([.?!])\./g, "$1");
