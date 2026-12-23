import notes from "./coachNotes.json";
import { keywordIndex, similarity, pick, noteText } from "./search";
import { noteSource } from "./coachContext";

const WAIT = 25000; // the first question waits this long for the 23 MB search model
const texts = notes.map(noteText);
let worker, ready, asks, next;
function embed(list) {
  return new Promise((resolve, reject) => {
    asks.set(++next, { resolve, reject });
    worker.postMessage({ id: next, texts: list });
  });
}
export function stopSearch() {
  worker?.terminate();
  asks?.forEach((a) => a.reject(Error("Search stopped.")));
  worker = ready = null;
}
export function startSearch() {
  if (ready) return ready;
  asks = new Map();
  next = 0;
  try {
    worker = new Worker("/embed.js", { type: "module" });
  } catch {
    return Promise.resolve(null);
  }
  worker.onerror = () => {
    asks.forEach((a) => a.reject(Error("Search model unavailable.")));
    asks.clear();
  };
  worker.onmessage = ({ data }) => {
    const ask = asks.get(data.id);
    asks.delete(data.id);
    if (data.error) ask?.reject(Error(data.error));
    else ask?.resolve(data.vectors);
  };
  // After a failed download the next question tries again.
  const mine = worker;
  ready = embed(texts).catch(() => {
    if (worker === mine) stopSearch();
    return null;
  });
  return ready;
}
const late = (ms) => new Promise((done) => setTimeout(done, ms, null));
// The three closest notes. Without the model (still loading, offline, blocked), keyword search.
export async function findNotes(query) {
  const vectors = await Promise.race([startSearch(), late(WAIT)]);
  const asked =
    vectors &&
    (await Promise.race([embed([query]).catch(() => null), late(WAIT)]));
  const found = asked
    ? pick(vectors.map((v) => similarity(v, asked[0])), -Infinity)
    : pick(keywordIndex(texts)(query), 1e-9);
  return found.map((i) => noteSource(notes[i]));
}
