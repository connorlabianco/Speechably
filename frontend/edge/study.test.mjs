import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { readFileSync } from "node:fs";
import worker, { handle } from "./worker.mjs";
import { CONSENT, expire, wavSeconds } from "./study.mjs";

const origin = "https://local.example";
let db, env, bucket;
const sql = (f) => readFileSync(new URL("../migrations/" + f, import.meta.url), "utf8");
beforeEach(() => {
  db = new DatabaseSync(":memory:");
  db.exec("PRAGMA foreign_keys=ON");
  db.exec(sql("0001_studio.sql"));
  db.exec(sql("0002_study.sql"));
  db.exec(sql("0003_feedback.sql"));
  db.exec(sql("0004_coach_test.sql"));
  bucket = new Map();
  env = {
    STUDY: "main",
    SHARING: "on",
    COACH_TEST: "on",
    VOICES: {
      put: async (k, v) => void bucket.set(k, v),
      delete: async (keys) => void [keys].flat().forEach((k) => bucket.delete(k)),
    },
    DB: {
      prepare: (q) => ({
        bind: (...args) => ({
          first: async () => db.prepare(q).get(...args) ?? null,
          all: async () => ({ results: db.prepare(q).all(...args) }),
          run: async () => ({ meta: db.prepare(q).run(...args) }),
        }),
      }),
    },
  };
  const add = db.prepare("INSERT INTO clips(id,seq,kind,truth,why,score,old_flag,text,source) VALUES(?,?,?,?,?,?,?,?,?)");
  for (let i = 0; i < 4; i++) {
    add.run("kf" + i, i, "known", "fits", "They fit.", -0.9, 0, "Good news " + i, "test");
    add.run("ko" + i, i, "known", "off", "They differ.", 0.9, 1, "Bad news " + i, "test");
    add.run("p" + i, i, "pick", null, null, 0.7, 1, "Line " + i, "test");
    add.run("r" + i, i, "random", null, null, -0.1, 0, "Line " + i, "test");
  }
});
const call = (path, data, { method = "POST", from = origin } = {}) =>
  handle(new Request(origin + "/api/" + path, { method, headers: { Origin: from, "Content-Type": "application/json" },
    body: method === "GET" ? undefined : JSON.stringify(data) }), env);
async function start(arm) {
  for (;;) {
    const s = await (await call("study/start", {})).json();
    if (!arm || s.arm === arm) return s;
  }
}
const talk = "talkabcdefghijklmnopqr";
const signals = { voice_unhappy: 0.9, voice_neutral: 0.08, voice_happy: 0.02, words_unhappy: 0.01, words_neutral: 0.09, words_happy: 0.9,
  valence: 0.3, arousal: 0.6, dominance: 0.55, reliability: 0.94, snr_db: 31.5, n_words: 9 };
const counts = { lines: 22, unclear: 3, new_flags: 2, old_flags: 7, both_flags: 1, plain_lines: 6, seconds: 120 };
const reply = (session, more) => call("study/answer", { session, answer: "off", ms: 900, position: 0, version: "tone-1", ...more });

test("without their settings both features are off and hidden", async () => {
  delete env.STUDY;
  delete env.SHARING;
  const c = await (await call("auth-config", null, { method: "GET" })).json();
  assert.deepEqual([c.study, c.sharing], [null, false]);
  assert.equal((await call("study/start", {})).status, 404);
  assert.equal((await call("share", {})).status, 404);
  assert.equal(db.prepare("SELECT count(*) n FROM trials").get().n, 0);
  env.STUDY = "typo";
  assert.equal((await call("study/start", {})).status, 404);
});

test("visitors split about evenly, and the clips never reveal type, score or answer", async () => {
  let tutorials = 0;
  for (let i = 0; i < 400; i++) {
    const s = await start();
    if (s.arm === "sample") {
      assert.equal(s.clips, null);
      continue;
    }
    tutorials++;
    assert.deepEqual(s.clips.map((c) => c.known), [true, true, false, false]);
    for (const c of s.clips) assert.deepEqual(Object.keys(c).sort(), ["id", "known", "text"]);
    assert.deepEqual(new Set(s.clips.slice(2).map((c) => c.id[0])), new Set(["p", "r"]));
    assert.deepEqual(new Set(s.clips.slice(0, 2).map((c) => c.id.slice(0, 2))), new Set(["kf", "ko"]));
  }
  assert.ok(tutorials > 150 && tutorials < 250, String(tutorials));
});

test("a known clip explains itself only after the answer; an everyday clip never does", async () => {
  const s = await start("tutorial");
  const off = s.clips.find((c) => c.id.startsWith("ko")), pick = s.clips.find((c) => c.id[0] === "p");
  assert.deepEqual(await (await reply(s.session, { clip: off.id })).json(), { truth: "off", why: "They differ." });
  assert.deepEqual(await (await reply(s.session, { clip: pick.id })).json(), { truth: null });
  const row = db.prepare("SELECT kind,source,old_flag,score,answer FROM answers WHERE item=?").get(pick.id);
  assert.deepEqual({ ...row }, { kind: "pick", source: "tutorial", old_flag: 1, score: 0.7, answer: "off" });
});

test("the first answer counts once; a clip that was not served is refused", async () => {
  const s = await start("tutorial"), pick = s.clips.find((c) => c.id[0] === "p");
  await reply(s.session, { clip: pick.id });
  await reply(s.session, { clip: pick.id, answer: "fits" });
  assert.equal(db.prepare("SELECT answer FROM answers WHERE item=?").get(pick.id).answer, "off");
  assert.equal(db.prepare("SELECT ratings FROM clips WHERE id=?").get(pick.id).ratings, 1);
  const other = ["p0", "p1", "p2", "p3"].find((id) => id !== pick.id);
  assert.equal((await reply(s.session, { clip: other })).status, 404);
});

test("ratings stay even across the everyday clips, however many people come", async () => {
  for (let i = 0; i < 42; i++) {
    const s = await start("tutorial");
    for (const c of s.clips.slice(2)) await reply(s.session, { clip: c.id });
  }
  const counts = db.prepare("SELECT ratings FROM clips WHERE kind<>'known'").all().map((r) => r.ratings);
  assert.ok(Math.max(...counts) - Math.min(...counts) <= 1, counts.join());
});

test("someone who took part before is marked, so the results can leave them out", async () => {
  const a = await (await call("study/start", {})).json(), b = await (await call("study/start", { returning: true })).json();
  const mark = (id) => db.prepare("SELECT returning_visitor r FROM trials WHERE id=?").get(id).r;
  assert.deepEqual([mark(a.session), mark(b.session)], [0, 1]);
});

test("A/A check: people are split, but both groups get the sample page", async () => {
  env.STUDY = "aa";
  const arms = new Set();
  for (let i = 0; i < 60; i++) {
    const s = await start();
    arms.add(s.arm);
    assert.equal(s.clips, null);
  }
  assert.deepEqual([...arms].sort(), ["sample", "tutorial"]);
});

test("own lines: bad values are refused, and no words can be stored", async () => {
  const { session } = await start();
  const line = "abcdefghijklmnopqrstuv";
  const ok = { line, kind: "new", score: 0.6, old_flag: true, seconds: 3.2, lean: 0.8, talk, signals };
  assert.equal((await reply(session, { ...ok, text: "my secret" })).status, 200);
  assert.ok(!JSON.stringify(db.prepare("SELECT * FROM answers").all()).includes("secret"));
  for (const bad of [{ kind: "known" }, { score: 7 }, { seconds: 0 }, { lean: "x" }, { line: "a b" }, { answer: "maybe" }, { ms: -1 }, { version: "x y" }])
    assert.equal((await reply(session, { ...ok, ...bad })).status, 400, JSON.stringify(bad));
  assert.equal((await call("study/event", { session, name: "check_shown", detail: "new:2 old:1 random:1" })).status, 200);
  await call("study/event", { session, name: "check_done", detail: "my name is John Smith" });
  assert.equal(db.prepare("SELECT detail FROM events WHERE name='check_done'").get().detail, null);
  assert.equal((await call("study/event", { session, name: "anything" })).status, 400);
});

test("leaving deletes everything, also after the study is switched off; other sites cannot call it", async () => {
  const { session } = await start("tutorial");
  await call("study/event", { session, name: "tutorial_done" });
  await reply(session, { line: "abcdefghijklmnopqrstuv", kind: "new", score: 0.6, seconds: 3, lean: 0.8, talk, signals });
  await call("study/talk", { session, talk, version: "tone-1", counts });
  assert.equal((await call("study", { session }, { method: "DELETE", from: "https://evil.example" })).status, 403);
  env.STUDY = "off";
  assert.equal((await call("study", { session }, { method: "DELETE" })).status, 200);
  assert.equal(db.prepare("SELECT count(*) n FROM trials WHERE id=?").get(session).n, 0);
  for (const t of ["answers", "events", "talks"]) assert.equal(db.prepare(`SELECT count(*) n FROM ${t}`).get().n, 0, t);
});

test("own lines keep the models' numbers and the recording's counts, and nothing else", async () => {
  const { session } = await start();
  const send = (n, more) => reply(session, { line: "abcdefghijklmnopqrst0" + n, kind: "new", score: 0.6, seconds: 3, lean: 0.8, talk, signals, ...more });
  const stored = (n) => db.prepare("SELECT talk,signals FROM answers WHERE item=?").get("abcdefghijklmnopqrst0" + n);
  assert.equal((await send(1)).status, 200);
  assert.deepEqual(JSON.parse(stored(1).signals), signals);
  assert.equal(stored(1).talk, talk);
  // Words, tokens or an unknown field are never stored, and the answer still counts.
  let n = 2;
  for (const bad of [{ ...signals, tokens: [31414, 232] }, { ...signals, n_words: "my secret" }, { ...signals, valence: 7 }, undefined]) {
    assert.equal((await send(n, { signals: bad })).status, 200);
    assert.equal(stored(n++).signals, null);
  }
  assert.equal((await call("study/talk", { session, talk, version: "tone-1", counts })).status, 200);
  assert.equal((await call("study/talk", { session, talk, version: "tone-1", counts })).status, 200);
  assert.equal((await call("study/talk", { session, talk, version: "tone-1", counts: { ...counts, title: "My talk" } })).status, 400);
  const rows = db.prepare("SELECT counts FROM talks").all();
  assert.equal(rows.length, 1);
  assert.deepEqual(JSON.parse(rows[0].counts), counts);
});

test("rate limit", async () => {
  let keys = [];
  env.LIMITER = { limit: async ({ key }) => (keys.push(key), { success: false }) };
  assert.equal((await call("study/start", {})).status, 429);
  assert.equal(keys.length, 1);
  assert.equal(db.prepare("SELECT count(*) n FROM trials").get().n, 0);
});

function wav(seconds = 2, rate = 16000) {
  const n = seconds * rate, b = new Uint8Array(44 + n * 2), v = new DataView(b.buffer);
  const t = (at, s) => [...s].forEach((c, i) => v.setUint8(at + i, c.charCodeAt(0)));
  t(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); t(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); t(36, "data"); v.setUint32(40, n * 2, true);
  return b;
}
const donor = "ABCDEFGHIJKLMNOPQRSTUV";
const line = () => crypto.randomUUID().replaceAll("-", "");
const good = { consent: CONSENT, adult: true, donor, text: "Hello there.", answer: "off", score: 0.4, version: "tone-1" };
function send(data = good, bytes = wav()) {
  const form = new FormData();
  form.append("clip", new Blob([bytes], { type: "audio/wav" }), "line.wav");
  form.append("data", JSON.stringify({ line: line(), ...data }));
  return handle(new Request(origin + "/api/share", { method: "POST", headers: { Origin: origin }, body: form }), env);
}

test("sharing: stored privately with an expiry, and the code only as a hash", async () => {
  assert.equal((await send()).status, 201);
  const r = db.prepare("SELECT * FROM shares").get();
  assert.ok(!JSON.stringify(r).includes(donor));
  assert.ok(Math.abs(r.expires - r.created - 730 * 86400000) < 5);
  assert.deepEqual([...bucket.keys()], ["clips/" + r.id + ".wav"]);
  assert.equal(JSON.parse(r.data).seconds, 2);
});

test("sharing: refused without consent to the current wording, an adult, or a real clip", async () => {
  assert.equal((await send({ ...good, consent: "2020-01" })).status, 403);
  assert.equal((await send({ ...good, adult: false })).status, 403);
  assert.equal((await send({ ...good, donor: "x" })).status, 400);
  assert.equal((await send(good, new Uint8Array(50000))).status, 400);
  assert.equal((await send(good, wav(2, 44100))).status, 400);
  assert.equal((await send(good, wav(60))).status, 413);
  assert.equal(bucket.size, 0);
  assert.equal(db.prepare("SELECT count(*) n FROM shares").get().n, 0);
  assert.equal(wavSeconds(wav(3)), 3);
});

test("sharing: a failed upload leaves no record", async () => {
  env.VOICES.put = async () => { throw Error("down"); };
  const form = new FormData();
  form.append("clip", new Blob([wav()]), "line.wav");
  form.append("data", JSON.stringify({ ...good, line: line() }));
  const res = await worker.fetch(new Request(origin + "/api/share", { method: "POST", headers: { Origin: origin }, body: form }), env);
  assert.equal(res.status, 503);
  assert.equal(db.prepare("SELECT count(*) n FROM shares").get().n, 0);
});

test("sharing: audio is removed when the person deletes during the upload", async () => {
  const put = env.VOICES.put;
  env.VOICES.put = async (k, v) => {
    await call("share", { donor }, { method: "DELETE" });
    await put(k, v);
  };
  assert.equal((await send()).status, 409);
  assert.equal(bucket.size, 0);
});

test("sharing: audio stored before a failure is removed too", async () => {
  env.VOICES.put = async (k, v) => {
    bucket.set(k, v);
    throw Error("timeout");
  };
  await assert.rejects(send());
  assert.equal(bucket.size, 0);
  assert.equal(db.prepare("SELECT count(*) n FROM shares").get().n, 0);
});

test("sharing: limits hold for uploads that arrive together, and deleting many clips takes few queries", async () => {
  const slow = env.DB.prepare;
  let queries = 0;
  env.DB.prepare = (q) => {
    queries++;
    const s = slow(q);
    return { bind: (...a) => { const b = s.bind(...a); return { ...b, first: async () => (await new Promise((r) => setTimeout(r, 2)), b.first()) }; } };
  };
  const codes = await Promise.all(Array.from({ length: 230 }, () => send().then((r) => r.status)));
  assert.equal(codes.filter((c) => c === 201).length, 200);
  assert.equal(bucket.size, 200);
  queries = 0;
  assert.deepEqual(await (await call("share", { donor }, { method: "DELETE" })).json(), { deleted: 200 });
  assert.ok(queries <= 3, String(queries));
  assert.equal(bucket.size, 0);
});

test("sharing: sending the same line again does not store it twice", async () => {
  const again = { ...good, line: line() };
  assert.equal((await send(again)).status, 201);
  assert.equal((await send(again)).status, 200);
  assert.equal(bucket.size, 1);
});

test("reactions: one row per line, kept apart from the study's answers", async () => {
  const { session } = await start();
  const line = "lineabcdefghijklmnopqr";
  const react = (more) => call("study/feedback", { session, line, label: "strong", vote: "agree", heard: null, played: true,
    score: 0.9, seconds: 3.2, signals, version: "tone-1", ...more });
  assert.equal((await react()).status, 200);
  assert.equal((await react({ vote: "disagree", heard: "fits", text: "my secret words" })).status, 200);
  const rows = db.prepare("SELECT * FROM feedback").all();
  assert.equal(rows.length, 1);
  assert.deepEqual([rows[0].label, rows[0].vote, rows[0].heard, rows[0].played], ["strong", "disagree", "fits", 1]);
  assert.ok(!JSON.stringify(rows).includes("secret"));
  assert.equal(db.prepare("SELECT count(*) n FROM answers").get().n, 0);
  assert.equal((await react({ line: "unsureabcdefghijklmnop", label: "unsure", vote: null, heard: "off" })).status, 200);
  for (const bad of [
    { label: "unsure", vote: "agree", heard: null }, // nothing to agree with
    { label: "unsure", vote: null, heard: null },
    { label: "match", vote: null, heard: "off" },
    { label: "match", vote: "agree", heard: "off" },
    { label: "neutral", vote: "disagree", heard: "off" },
    { label: "constructor", vote: "agree" },
    { vote: "maybe" }, { played: 1 }, { score: 5 }, { seconds: 0 }, { line: "short" }, { version: "x" },
  ])
    assert.equal((await react(bad)).status, 400, JSON.stringify(bad));
  assert.equal((await react({ session: "nobodyabcdefghijklmnop" })).status, 404);
  await react({ line: "secondabcdefghijklmnop", signals: { note: "words" } });
  assert.equal(db.prepare("SELECT signals FROM feedback WHERE line LIKE 'second%'").get().signals, null);
  assert.equal((await call("study", { session }, { method: "DELETE" })).status, 200);
  assert.equal(db.prepare("SELECT count(*) n FROM feedback").get().n, 0);
});

test("reactions: a full browser can still change an answer", async () => {
  const { session } = await start();
  const add = db.prepare("INSERT INTO feedback VALUES(?,?,'match','agree',NULL,1,0,1,NULL,'tone-1',0,0)");
  for (let i = 0; i < 500; i++) add.run(session, "full" + String(i).padStart(20, "0"));
  const react = (line, vote) => call("study/feedback", { session, line, label: "match", vote, played: false, score: 0, seconds: 1, signals, version: "tone-1" });
  assert.equal((await react("full" + "0".repeat(20), "disagree")).status, 200);
  assert.equal((await react("oneabcdefghijklmnopqrst", "agree")).status, 409);
});

const answered = { reply: "replyabcdefghijklmnopq", position: 0, ok: true, ms: 2100, cited: 1, talks: false, model: "gemini-3.5-flash-lite", version: "coach-1" };
test("coach test: a person gets one group and keeps it, and the split is even", async () => {
  const arms = [];
  for (let i = 0; i < 200; i++) {
    const { session } = await start();
    const [a, b] = await Promise.all([1, 2].map(async () => (await (await call("study/coach", { session })).json()).arm));
    assert.equal(a, b);
    arms.push(a);
  }
  const notes = arms.filter((a) => a === "notes").length;
  assert.ok(notes > 65 && notes < 135, "split " + notes);
  assert.equal(arms.filter((a) => a === "plain").length, 200 - notes);
});
test("coach test: replies are stored without words, votes can change, leaving deletes all", async () => {
  const { session } = await start();
  const post = (path, more) => call("study/coach" + path, { session, ...more });
  assert.deepEqual(await (await post("/reply", answered)).json(), { ok: false }); // no group yet, so nothing is stored
  await post("");
  assert.deepEqual(await (await post("/reply", { ...answered, text: "my secret question" })).json(), { ok: true });
  assert.deepEqual(await (await post("/reply", answered)).json(), { ok: false }); // sent twice, stored once
  const vote = (v, reply = answered.reply) => post("/vote", { reply, vote: v });
  assert.equal((await vote("up")).status, 200);
  assert.equal((await vote("down")).status, 200);
  assert.equal((await vote("maybe")).status, 400);
  assert.equal((await vote("up", "otherabcdefghijklmnopq")).status, 404);
  const rows = db.prepare("SELECT * FROM coach_replies").all();
  assert.equal(rows.length, 1);
  assert.equal(rows[0].vote, "down");
  assert.ok(!JSON.stringify(rows).includes("secret"));
  for (const bad of [{ position: -1 }, { ok: 1 }, { ms: 1e9 }, { cited: 50 }, { talks: "no" }, { version: "tone-1" }, { model: "my name is Ann" }, { reply: "x" }])
    assert.equal((await post("/reply", { ...answered, reply: "nextaabcdefghijklmnopq", ...bad })).status, 400, JSON.stringify(bad));
  // A failed reply cannot be rated.
  await post("/reply", { ...answered, reply: "failabcdefghijklmnopqr", ok: false, model: null });
  assert.equal((await vote("up", "failabcdefghijklmnopqr")).status, 404);
  await call("study", { session }, { method: "DELETE" });
  assert.equal(db.prepare("SELECT (SELECT count(*) FROM coach_people)+(SELECT count(*) FROM coach_replies) n").get().n, 0);
});
test("coach test: one person cannot rate another's reply, and the switch turns it off", async () => {
  const [a, b] = [await start(), await start()];
  for (const s of [a, b]) await call("study/coach", { session: s.session });
  await call("study/coach/reply", { session: a.session, ...answered });
  assert.equal((await call("study/coach/vote", { session: b.session, reply: answered.reply, vote: "down" })).status, 404);
  env.COACH_TEST = "off";
  assert.equal((await call("study/coach", { session: a.session })).status, 404);
  assert.equal((await (await call("auth-config", null, { method: "GET" })).json()).coach_test, false);
  env.COACH_TEST = "on";
  env.STUDY = "off";
  assert.equal((await (await call("auth-config", null, { method: "GET" })).json()).coach_test, false);
});

test("malformed requests are refused, not crashes", async () => {
  for (const bad of [null, [], 5, "x"]) assert.equal((await call("study/start", bad)).status, 400);
  for (const version of [["tone-1"], 5, "", null, "my name"]) assert.equal((await send({ ...good, version })).status, 400);
});

test("sharing: deletion by code works after sharing is switched off and touches nobody else", async () => {
  await send();
  await send();
  await send({ ...good, donor: "ZZZZZZZZZZZZZZZZZZZZZZ" });
  env.SHARING = "off";
  assert.equal((await send()).status, 404);
  assert.deepEqual(await (await call("share", { donor }, { method: "DELETE" })).json(), { deleted: 2 });
  assert.equal(bucket.size, 1);
});

test("sharing: the daily job deletes expired clips and their audio", async () => {
  await send();
  assert.equal(await expire(env), 0);
  assert.equal(await expire(env, Date.now() + 731 * 86400000), 1);
  assert.equal(bucket.size, 0);
  assert.equal(db.prepare("SELECT count(*) n FROM shares").get().n, 0);
});
