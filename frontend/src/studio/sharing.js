// Optional voice sharing. The choice, and the code that lets a person delete what they shared, stay in
// this browser. Only a line the person rated is ever sent, and only after they said yes.
import { apiFetch, API_BASE_URL } from "../services/api";
import { newCode } from "./study";

export const CONSENT = "2026-12"; // must match edge/study.mjs; change both when the wording changes
const KEY = "speechably.share";
export function choice() {
  try {
    const v = JSON.parse(localStorage.getItem(KEY));
    return v?.consent === CONSENT || v?.donor ? v : null;
  } catch {
    return null;
  }
}
export const agreed = () => {
  const v = choice();
  return v?.answer === "yes" && v.consent === CONSENT;
};
export function decide(answer) {
  const donor = choice()?.donor || (answer === "yes" ? newCode() : undefined);
  const v = { answer, consent: CONSENT, donor };
  try {
    localStorage.setItem(KEY, JSON.stringify(v));
  } catch {
    // Sharing needs the deletion code to be kept, so without storage the answer can only be no.
    try {
      localStorage.removeItem(KEY);
    } catch {}
    if (answer === "yes") throw Error("Your browser cannot save this choice, so nothing will be shared.");
    if (donor)
      throw Error("Sharing is off, but your browser could not keep your deletion code. Save it now: " + donor);
  }
  return v;
}

// One line cut out of the review's 16 kHz 16-bit mono WAV.
export async function cut(blob, start, end) {
  const from = 44 + Math.floor(start * 16000) * 2;
  const to = Math.min(blob.size, 44 + Math.ceil(end * 16000) * 2);
  const head = new DataView(await blob.slice(0, 44).arrayBuffer());
  if (head.byteLength < 44 || head.getUint32(24, true) !== 16000 || head.getUint16(34, true) !== 16 || to <= from)
    throw Error("This recording cannot be shared.");
  head.setUint32(4, 36 + to - from, true);
  head.setUint32(40, to - from, true);
  return new Blob([head, blob.slice(from, to)], { type: "audio/wav" });
}
export async function send(blob, line, answer, version, code) {
  const v = choice();
  if (!agreed()) return;
  const form = new FormData();
  form.append("clip", await cut(blob, line.start, line.end), "line.wav");
  form.append(
    "data",
    JSON.stringify({
      consent: CONSENT,
      adult: true,
      donor: v.donor,
      line: code, // lets a retry replace a failed upload instead of adding a second copy
      text: line.text,
      answer,
      score: line.mismatch_score,
      version,
    }),
  );
  const r = await fetch(API_BASE_URL + "/share", { method: "POST", body: form });
  if (!r.ok) throw Error((await r.json().catch(() => null))?.error || "Sharing failed. Nothing was saved.");
}
export async function removeAll(donor = choice()?.donor) {
  return (await apiFetch("/share", { method: "DELETE", json: { donor } })).deleted;
}
