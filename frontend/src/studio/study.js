// The listening study's client side: a random session code, answers and a few named events.
// Nothing here runs unless the server says a study is on, and never for people who opted out or
// whose browser sends a "do not track" signal.
import { apiFetch } from "../services/api";
import { pace } from "./review";

const KEY = "speechably.study";
const read = () => {
  try {
    return JSON.parse(localStorage.getItem(KEY));
  } catch {
    return null;
  }
};
const write = (v) => {
  try {
    localStorage.setItem(KEY, JSON.stringify(v));
    return true;
  } catch {
    return false;
  }
};
export const declined = () =>
  read()?.out === true || navigator.globalPrivacyControl === true || navigator.doNotTrack === "1";

const codes = (v) => [...new Set([...(v?.past || []), v?.session].filter(Boolean))];
export const enrolled = () => codes(read()).length > 0; // also when tracking was declined afterwards

let joining;
// The session is created once per browser and phase, so a person keeps the page they first saw.
export function join(phase) {
  if (!phase || declined()) return Promise.resolve(null);
  const now = read();
  if (now?.session && now.phase === phase) return Promise.resolve(now);
  // Without storage the code would be lost, and with it the person's way to delete their answers.
  if (!write({ ...now, joining: true })) return Promise.resolve(null);
  joining ||= apiFetch("/study/start", { method: "POST", json: { returning: codes(now).length > 0 } })
    .then((s) => {
      // Keep earlier codes, so leaving later deletes everything this browser ever sent.
      write({ ...s, past: codes(now) });
      return s;
    })
    .catch(() => null)
    .finally(() => {
      joining = null;
    });
  return joining;
}
export const session = () => (declined() ? null : read());
export const seen = (patch) => write({ ...read(), ...patch });
export async function leave() {
  for (const id of codes(read()))
    await apiFetch("/study", { method: "DELETE", json: { session: id } }).catch((e) => {
      if (e.status !== 404) throw e; // already gone
    });
  if (!write({ out: true }))
    try {
      localStorage.removeItem(KEY);
    } catch {}
}
export function event(name, detail) {
  const s = session();
  if (s?.session)
    apiFetch("/study/event", { method: "POST", json: { session: s.session, name, detail } }).catch(() => {});
}
export const answer = (data) =>
  apiFetch("/study/answer", { method: "POST", json: { session: session()?.session, ...data } });

const lean = (t) => t.happy - t.unhappy;
export const newCode = () =>
  btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(16))))
    .replaceAll("+", "-")
    .replaceAll("/", "_")
    .replaceAll("=", "");
function shuffle(list, random) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
const isOld = (r) => r.status === "incongruent";
const isNew = (r) => r.outcome === "mismatch";
const usable = (r) =>
  r.outcome && r.outcome !== "unsure" && r.end - r.start >= 1.2 && r.n_words >= 4 && pace(r) < 260;
const isPlain = (r) => usable(r) && Math.abs(lean(r.word_tone)) >= 0.5 && !isNew(r) && !isOld(r);
// What the models measured on one line: numbers only, never words, tokens or audio.
export const signals = (r) => ({
  voice_unhappy: r.tone.unhappy,
  voice_neutral: r.tone.neutral,
  voice_happy: r.tone.happy,
  words_unhappy: r.word_tone.unhappy,
  words_neutral: r.word_tone.neutral,
  words_happy: r.word_tone.happy,
  valence: r.voice_raw?.valence,
  arousal: r.voice_raw?.arousal,
  dominance: r.voice_raw?.dominance,
  reliability: r.voice_reliability,
  snr_db: r.prosody?.snr_db,
  n_words: r.n_words,
});
// How many lines a recording had and how many each version flagged, also when nothing was flagged.
export function talkCounts(rows) {
  const n = (f) => rows.filter(f).length;
  return {
    lines: rows.length,
    unclear: n((r) => !r.outcome || r.outcome === "unsure"),
    new_flags: n(isNew),
    old_flags: n(isOld),
    both_flags: n((r) => isNew(r) && isOld(r)),
    plain_lines: n(isPlain),
    seconds: Math.round(rows.at(-1).end),
  };
}
export function logTalk(talk, rows, version) {
  const s = session();
  if (s?.session)
    apiFetch("/study/talk", { method: "POST", json: { session: s.session, talk, version, counts: talkCounts(rows) } }).catch(() => {});
}
// Up to four lines of a person's own talk to replay before they see the results: two the app flags,
// one only the previous version flagged and one neither did. The last has emotional words and a
// similar length, so the comparison is fair. "aa" shows random lines only.
export function pickLines(rows, { aa = false, random = Math.random } = {}) {
  const lines = rows
    .map((r, i) => ({ r, i, len: r.end - r.start }))
    .filter(({ r }) => usable(r));
  const old = ({ r }) => isOld(r);
  const flaggedNow = ({ r }) => isNew(r);
  const calm = lines.filter(({ r }) => isPlain(r));
  const card = (kind) => (x) => ({
    index: x.i,
    kind,
    old_flag: old(x),
    score: x.r.mismatch_score,
    seconds: Math.round(x.len * 100) / 100,
    lean: Math.round(lean(x.r.word_tone) * 1000) / 1000,
  });
  if (aa) {
    const plain = shuffle(calm, random).slice(0, 2);
    return shuffle(plain.map((x, k) => card(k ? "random" : "new")(x)), random);
  }
  const fresh = lines.filter(flaggedNow).sort((a, b) => a.r.rank - b.r.rank).slice(0, 2);
  const before = lines
    .filter((x) => old(x) && !flaggedNow(x))
    .sort((a, b) => (b.r.p_incongruent ?? 0) - (a.r.p_incongruent ?? 0))
    .slice(0, 1);
  const flags = [...fresh, ...before];
  if (!flags.length) return [];
  const typical = flags.reduce((s, x) => s + x.len, 0) / flags.length;
  const near = calm.filter((x) => x.len >= typical / 2 && x.len <= typical * 2);
  const one = shuffle(near.length ? near : calm, random).slice(0, 1);
  return shuffle([...fresh.map(card("new")), ...before.map(card("old")), ...one.map(card("random"))], random);
}
export const tally = (cards) =>
  ["new", "old", "random"].map((k) => k + ":" + cards.filter((c) => c.kind === k).length).join(" ");

// What a reaction in the review is about. A line that was edited, or that an earlier version labeled,
// has nothing the person could fairly react to.
export function feedbackLabel(r) {
  if (r.edited || !r.outcome || !r.tone || !r.word_tone) return null;
  if (r.outcome === "mismatch") return r.strength === "strong" ? "strong" : "possible";
  return r.outcome;
}
export const canReact = (config, id) =>
  Boolean(config.study && session()?.session && id && !id.startsWith("cloud-") && !/^\d+$/.test(id));
export function react(r, version, { line, vote, heard, played, label = feedbackLabel(r) }) {
  // For pace, the length and word count are those of the stretch the chip is about.
  const fast = label === "fast";
  return apiFetch("/study/feedback", {
    method: "POST",
    json: {
      session: session()?.session,
      line,
      label,
      vote: vote ?? null,
      heard: heard ?? null,
      played: Boolean(played),
      score: r.mismatch_score,
      seconds: Math.round((fast ? r.stretch.seconds : r.end - r.start) * 100) / 100,
      signals: { ...signals(r), ...(fast && { n_words: r.stretch.words }) },
      version,
    },
  });
}

// The coach A/B test (docs/COACH_TEST.md). Raise the version when the instructions, notes or model order change.
export const COACH = "coach-2";
// Resolves to { notes, counted }. Anyone who is not in the test gets the full coach and is not counted.
export async function coachGroup(config) {
  const full = { notes: true, counted: false };
  const s = session();
  if (!config?.coach_test || !s?.session) return full;
  try {
    const arm = s.coach || (await apiFetch("/study/coach", { method: "POST", json: { session: s.session } })).arm;
    if (!s.coach) seen({ coach: arm });
    return { notes: arm === "notes" || s.phase === "aa", counted: true };
  } catch {
    return full;
  }
}
// The reply is stored before anyone can rate it, so unrated replies count too.
export const logReply = (data) =>
  apiFetch("/study/coach/reply", { method: "POST", json: { session: session()?.session, version: COACH, ...data } }).catch(() => {});
export const rateReply = (reply, vote) =>
  apiFetch("/study/coach/vote", { method: "POST", json: { session: session()?.session, reply, vote } });
