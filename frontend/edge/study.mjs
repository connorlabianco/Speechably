// The listening study (/api/study) and optional voice sharing (/api/share). See docs/STUDY.md.
// Neither needs an account. Scores and answers for the tutorial's clips stay on the server: the page
// is told a clip's answer only after the person has given theirs, and never the model's score.
import { base64url } from "jose";

export const PHASES = ["aa", "pilot", "main"];
export const CONSENT = "2026-12"; // change with the wording in src/studio/Share.js
export const KEEP_DAYS = 730;
const CLIP_BYTES = 1300000; // 40 s of 16 kHz 16-bit mono
const DONOR_CLIPS = 200;
const TOTAL_BYTES = 8e9; // stay inside the 10 GB free tier
const DAY_CLIPS = 500; // for the whole site, so nobody can fill the bucket quickly
const ANSWERS = ["fits", "off", "unsure"];
// A reaction to a label: thumbs for a claim, and what the person heard after a thumbs down on match or
// mismatch. "Can't tell" makes no claim, so it takes only what they heard.
const LABELS = { strong: true, possible: true, match: true, neutral: false, fast: false, unsure: null };
const reaction = ({ label, vote, heard }) => {
  if (!Object.hasOwn(LABELS, label)) return false;
  if (LABELS[label] === null) return vote == null && ANSWERS.includes(heard);
  return ["agree", "disagree"].includes(vote) &&
    (heard == null || (LABELS[label] && vote === "disagree" && ANSWERS.includes(heard)));
};
const EVENTS = ["tutorial_done", "tutorial_skipped", "analysis_started", "analysis_done", "check_shown", "check_done", "check_skipped"];

// What the models measured on a person's own line, and what a whole recording contained. Every field is a
// number with a fixed name and range, so neither can carry words, audio or anything that rebuilds them.
const SIGNALS = {
  voice_unhappy: [0, 1], voice_neutral: [0, 1], voice_happy: [0, 1],
  words_unhappy: [0, 1], words_neutral: [0, 1], words_happy: [0, 1],
  valence: [0, 1], arousal: [0, 1], dominance: [0, 1],
  reliability: [0, 1], snr_db: [-200, 200], n_words: [0, 500],
};
const COUNTS = Object.fromEntries(
  ["lines", "unclear", "new_flags", "old_flags", "both_flags", "plain_lines", "seconds"].map((k) => [k, [0, 100000]]));
const numbers = (v, fields) => {
  const names = Object.keys(fields);
  if (!v || typeof v !== "object" || Object.keys(v).length !== names.length) return null;
  const ok = names.every((k) => Number.isFinite(v[k]) && v[k] >= fields[k][0] && v[k] <= fields[k][1]);
  return ok ? JSON.stringify(Object.fromEntries(names.map((k) => [k, Math.round(v[k] * 1000) / 1000]))) : null;
};
const code = (n = 16) => base64url.encode(crypto.getRandomValues(new Uint8Array(n)));
const coin = () => (crypto.getRandomValues(new Uint8Array(1))[0] & 1) === 1;
const pick = (list) => list[crypto.getRandomValues(new Uint32Array(1))[0] % list.length];
const isCode = (v) => typeof v === "string" && /^[\w-]{22,43}$/.test(v);
const whole = (v, max) => Number.isInteger(v) && v >= 0 && v <= max;
const unit = (v) => typeof v === "number" && v >= -1 && v <= 1;
const isVersion = (v) => typeof v === "string" && /^tone-\d{1,3}$/.test(v);

export const features = (env) => ({
  study: env.DB && PHASES.includes(env.STUDY) ? env.STUDY : null,
  coach_test: Boolean(env.DB && PHASES.includes(env.STUDY) && env.COACH_TEST === "on"),
  sharing: Boolean(env.DB && env.VOICES && env.SHARING === "on"),
  shared_clips: Boolean(env.DB && env.VOICES), // clips may exist, so offer deletion
});

async function limited(env, req) {
  if (!env.LIMITER) return false;
  // The address is only the limiter's key for a minute. It is not written to the database.
  const { success } = await env.LIMITER.limit({ key: req.headers.get("CF-Connecting-IP") || "local" });
  return !success;
}
async function body(req, max = 4000) {
  const text = await req.text();
  if (text.length > max) return null;
  try {
    const v = JSON.parse(text);
    return v && typeof v === "object" && !Array.isArray(v) ? v : null;
  } catch {
    return null;
  }
}
const run = (env, sql, ...args) => env.DB.prepare(sql).bind(...args);

// Two clips with a known answer (one that fits, one that is off), then one line the model picked and
// one random line, in random order. The least rated clips go first, so ratings stay even across them.
async function draw(env) {
  const known = [];
  for (const truth of coin() ? ["fits", "off"] : ["off", "fits"]) {
    const { results } = await run(env, "SELECT id,text,kind FROM clips WHERE kind='known' AND truth=?", truth).all();
    if (results.length) known.push(pick(results));
  }
  const open = [];
  for (const kind of coin() ? ["pick", "random"] : ["random", "pick"]) {
    const { results } = await run(
      env,
      "SELECT id,text,kind FROM clips WHERE kind=? ORDER BY ratings, random() LIMIT 1",
      kind,
    ).all();
    open.push(...results);
  }
  return known.length === 2 && open.length === 2 ? [...known, ...open] : null;
}

async function study(req, env, path, phase, json, error) {
  const data = await body(req);
  if (!data) return error("Invalid JSON");
  if (path === "/study/start") {
    if (req.method !== "POST") return error("Not found", 404);
    const id = code();
    const clips = await draw(env);
    // Without clips everyone gets the sample. In the A/A check people are split as usual, but both
    // groups get the sample page, so any difference between them is chance or a fault.
    const arm = (clips || phase === "aa") && coin() ? "tutorial" : "sample";
    await run(env, "INSERT INTO trials(id,created,phase,arm,returning_visitor,clips) VALUES(?,?,?,?,?,?)", id, Date.now(), phase, arm,
      data.returning === true ? 1 : 0,
      arm === "tutorial" && phase !== "aa" ? JSON.stringify(clips.map((c) => c.id)) : null).run();
    return json({
      session: id,
      arm,
      phase,
      clips: arm === "tutorial" && phase !== "aa" ? clips.map((c) => ({ id: c.id, text: c.text, known: c.kind === "known" })) : null,
    }, 201);
  }
  if (!isCode(data.session)) return error("Invalid session");
  const trial = await run(env, "SELECT id,arm,clips FROM trials WHERE id=?", data.session).first();
  if (!trial) return error("Not found", 404);
  if (path === "/study" && req.method === "DELETE") {
    await run(env, "DELETE FROM trials WHERE id=?", trial.id).run();
    return json({ ok: true });
  }
  if (req.method !== "POST") return error("Not found", 404);
  if (path === "/study/event") {
    if (!EVENTS.includes(data.name)) return error("Invalid event");
    // Two fixed forms only, so no words can be stored here.
    const detail = /^(at \d{1,2}|new:\d old:\d random:\d)$/.test(data.detail) ? String(data.detail) : null;
    await run(env, "INSERT INTO events(trial,name,detail,created) VALUES(?,?,?,?) ON CONFLICT DO NOTHING",
      trial.id, data.name, detail, Date.now()).run();
    return json({ ok: true });
  }
  if (path === "/study/talk") {
    const counts = numbers(data.counts, COUNTS);
    if (!isCode(data.talk) || !isVersion(data.version) || !counts) return error("Invalid talk");
    await run(env,
      "INSERT INTO talks(trial,talk,created,version,counts) SELECT ?,?,?,?,? WHERE (SELECT count(*) FROM talks WHERE trial=?)<60 ON CONFLICT DO NOTHING",
      trial.id, data.talk, Date.now(), data.version, counts, trial.id).run();
    return json({ ok: true });
  }
  if (path.startsWith("/study/coach")) {
    if (!features(env).coach_test) return error("Not found", 404);
    return coach(env, trial, path, data, json, error);
  }
  if (path === "/study/feedback") {
    if (!isCode(data.line) || !reaction(data) || typeof data.played !== "boolean" || !unit(data.score) ||
      !(data.seconds > 0 && data.seconds <= 600) || !isVersion(data.version))
      return error("Invalid feedback");
    const now = Date.now();
    // Changing one's mind updates the same row.
    const saved = await run(env,
      `INSERT INTO feedback(trial,line,label,vote,heard,played,score,seconds,signals,version,created,changed)
       SELECT ?,?,?,?,?,?,?,?,?,?,?,? WHERE (SELECT count(*) FROM feedback WHERE trial=?)<500
         OR EXISTS (SELECT 1 FROM feedback WHERE trial=? AND line=?)
       ON CONFLICT(trial,line) DO UPDATE SET label=excluded.label, vote=excluded.vote, heard=excluded.heard,
         played=excluded.played, changed=excluded.changed`,
      trial.id, data.line, data.label, data.vote ?? null, data.heard ?? null, data.played ? 1 : 0, data.score,
      data.seconds, numbers(data.signals, SIGNALS), data.version, now, now, trial.id, trial.id, data.line).run();
    return saved.meta.changes ? json({ ok: true }) : error("Feedback is full for this browser.", 409);
  }
  if (path !== "/study/answer") return error("Not found", 404);
  if (!ANSWERS.includes(data.answer) || !whole(data.position, 20) || !whole(data.ms, 3600000) ||
    !isVersion(data.version))
    return error("Invalid answer");
  const add = (item, source, kind, old, score, own = {}) =>
    run(env,
      "INSERT INTO answers(trial,item,source,kind,old_flag,score,seconds,lean,talk,signals,position,answer,ms,version,created) SELECT ?,?,?,?,?,?,?,?,?,?,?,?,?,?,? WHERE (SELECT count(*) FROM answers WHERE trial=?)<60 ON CONFLICT DO NOTHING",
      trial.id, item, source, kind, old, score, own.seconds ?? null, own.lean ?? null, own.talk ?? null, own.signals ?? null, data.position, data.answer, data.ms, data.version, Date.now(), trial.id).run();
  if (data.clip !== undefined) {
    if (!JSON.parse(trial.clips || "[]").includes(data.clip)) return error("Not found", 404);
    const clip = await run(env, "SELECT id,kind,truth,why,score,old_flag FROM clips WHERE id=?", data.clip).first();
    if (!clip) return error("Not found", 404);
    const saved = await add(clip.id, "tutorial", clip.kind, clip.old_flag, clip.score);
    if (saved.meta.changes && clip.kind !== "known")
      await run(env, "UPDATE clips SET ratings=ratings+1 WHERE id=?", clip.id).run();
    return json(clip.kind === "known" ? { truth: clip.truth, why: clip.why } : { truth: null });
  }
  const signals = numbers(data.signals, SIGNALS);
  // Unexpected measurements are dropped, never stored; the person's answer still counts.
  if (!isCode(data.talk) || !isCode(data.line) || !["new", "old", "random"].includes(data.kind) || !unit(data.score) ||
    !unit(data.lean) || !(data.seconds > 0 && data.seconds <= 600))
    return error("Invalid answer");
  await add(data.line, "own", data.kind, data.old_flag ? 1 : 0, data.score,
    { seconds: data.seconds, lean: data.lean, talk: data.talk, signals });
  return json({ ok: true });
}

// The coach A/B test (docs/COACH_TEST.md). Questions and replies never reach this server.
async function coach(env, trial, path, data, json, error) {
  if (path === "/study/coach") {
    // Two requests at once cannot give one person two groups: the first row stays.
    await run(env, "INSERT INTO coach_people(trial,arm,created) VALUES(?,?,?) ON CONFLICT DO NOTHING",
      trial.id, coin() ? "notes" : "plain", Date.now()).run();
    return json(await run(env, "SELECT arm FROM coach_people WHERE trial=?", trial.id).first());
  }
  if (!isCode(data.reply)) return error("Invalid reply");
  if (path === "/study/coach/reply") {
    if (!whole(data.position, 1000) || typeof data.ok !== "boolean" || !whole(data.ms, 600000) || !whole(data.cited, 9) ||
      typeof data.talks !== "boolean" || !/^coach-\d{1,3}$/.test(data.version) ||
      !(data.model === null || /^gemini-[\w.-]{1,40}$/.test(data.model)))
      return error("Invalid reply");
    const saved = await run(env,
      `INSERT INTO coach_replies(trial,reply,position,ok,ms,cited,talks,model,version,created)
       SELECT trial,?,?,?,?,?,?,?,?,? FROM coach_people WHERE trial=?
         AND (SELECT count(*) FROM coach_replies WHERE trial=?)<500 ON CONFLICT DO NOTHING`,
      data.reply, data.position, data.ok ? 1 : 0, data.ms, data.cited, data.talks ? 1 : 0, data.model, data.version, Date.now(),
      trial.id, trial.id).run();
    return json({ ok: saved.meta.changes > 0 });
  }
  if (path === "/study/coach/vote") {
    if (!["up", "down"].includes(data.vote)) return error("Invalid vote");
    const saved = await run(env, "UPDATE coach_replies SET vote=?, voted=? WHERE trial=? AND reply=? AND ok=1",
      data.vote, Date.now(), trial.id, data.reply).run();
    return saved.meta.changes ? json({ ok: true }) : error("Not found", 404);
  }
  return error("Not found", 404);
}

const hash = async (v) =>
  base64url.encode(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(v))));
export function wavSeconds(bytes) {
  if (bytes.length < 44 + 8000) return 0;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (at) => String.fromCharCode(...bytes.subarray(at, at + 4));
  const ok = tag(0) === "RIFF" && tag(8) === "WAVE" && tag(12) === "fmt " && tag(36) === "data" &&
    view.getUint16(20, true) === 1 && view.getUint16(22, true) === 1 && view.getUint32(24, true) === 16000 &&
    view.getUint16(34, true) === 16 && view.getUint32(40, true) === bytes.length - 44;
  return ok ? (bytes.length - 44) / 32000 : 0;
}
const object = (id) => "clips/" + id + ".wav";

async function erase(env, rows) {
  // Audio first: if the bucket fails, the rows remain and the deletion can be retried.
  if (rows.length) await env.VOICES.delete(rows.map((r) => object(r.id)));
  await run(env, "DELETE FROM shares WHERE id IN (SELECT value FROM json_each(?))", JSON.stringify(rows.map((r) => r.id))).run();
  return rows.length;
}
async function share(req, env, json, error) {
  if (req.method === "DELETE") {
    const data = await body(req);
    if (!isCode(data?.donor)) return error("Invalid code");
    const { results } = await run(env, "SELECT id FROM shares WHERE donor=? LIMIT 1000", await hash(data.donor)).all();
    return json({ deleted: await erase(env, results) });
  }
  if (req.method !== "POST") return error("Not found", 404);
  if (Number(req.headers.get("content-length")) > CLIP_BYTES + 10000) return error("Clip too long", 413);
  let form, data;
  try {
    form = await req.formData();
    data = JSON.parse(form.get("data"));
  } catch {
    return error("Invalid clip");
  }
  const file = form.get("clip");
  if (data?.consent !== CONSENT || data.adult !== true) return error("Consent required", 403);
  if (!isCode(data.donor) || !isCode(data.line) || !ANSWERS.includes(data.answer) || typeof data.text !== "string" ||
    data.text.length > 2000 || !unit(data.score) || !isVersion(data.version) ||
    typeof file?.arrayBuffer !== "function")
    return error("Invalid clip");
  if (file.size > CLIP_BYTES) return error("Clip too long", 413);
  const bytes = new Uint8Array(await file.arrayBuffer());
  const seconds = wavSeconds(bytes);
  if (!seconds) return error("Invalid clip");
  const donor = await hash(data.donor);
  await expire(env, Date.now(), 20); // a second safeguard beside the daily job
  const id = crypto.randomUUID(), now = Date.now();
  // The limits are part of the insert, so uploads arriving together cannot slip past them.
  const saved = await run(env,
    `INSERT INTO shares(id,donor,line,created,expires,bytes,consent,data) SELECT ?,?,?,?,?,?,?,?
     WHERE (SELECT count(*) FROM shares WHERE donor=?)<? AND (SELECT count(*) FROM shares WHERE created>?)<?
       AND (SELECT coalesce(sum(bytes),0) FROM shares)+?<=? ON CONFLICT DO NOTHING`,
    id, donor, data.line, now, now + KEEP_DAYS * 86400000, bytes.length, CONSENT,
    JSON.stringify({ text: data.text, answer: data.answer, score: data.score, seconds, version: data.version }),
    donor, DONOR_CLIPS, now - 86400000, DAY_CLIPS, bytes.length, TOTAL_BYTES).run();
  if (!saved.meta.changes) {
    const same = await run(env, "SELECT id FROM shares WHERE donor=? AND line=?", donor, data.line).first();
    if (same) return json({ ok: true }); // already shared, for example after a reload
  }
  if (!saved.meta.changes) return error("Sharing is full for now. Nothing was saved.", 409);
  try {
    await env.VOICES.put(object(id), bytes, { httpMetadata: { contentType: "audio/wav" } });
  } catch (e) {
    await erase(env, [{ id }]).catch(() => {}); // the row stays if this fails too, so the daily job retries
    throw e;
  }
  // Deleted while it was uploading: the row is gone, so the audio must go as well.
  if (!(await run(env, "SELECT id FROM shares WHERE id=?", id).first())) {
    await env.VOICES.delete([object(id)]);
    return error("Deleted. Nothing was kept.", 409);
  }
  return json({ ok: true }, 201);
}

// Daily: remove shared clips past their date, also while sharing is switched off.
export async function expire(env, now = Date.now(), limit = 1000) {
  if (!env.DB || !env.VOICES) return 0;
  const { results } = await run(env, "SELECT id FROM shares WHERE expires<=? LIMIT ?", now, limit).all();
  return erase(env, results);
}

export async function route(req, env, path, { json, error }) {
  const on = features(env);
  const sharing = path === "/share";
  // Deleting always works, so nobody is locked out of removing their data by a switch.
  const removing = req.method === "DELETE" && env.DB && (!sharing || env.VOICES);
  if (!removing && !(sharing ? on.sharing : on.study)) return error("Not found", 404);
  if (await limited(env, req)) return error("Too many requests. Try again in a minute.", 429);
  return sharing ? share(req, env, json, error) : study(req, env, path, on.study, json, error);
}
