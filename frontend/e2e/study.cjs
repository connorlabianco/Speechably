// The listening study and voice sharing, end to end: a real browser against the real Worker with a
// local database and bucket. The speech models are replaced by fixed scores, so no model pack is needed.
//   npm run build && node e2e/study.cjs      (needs playwright and npx wrangler@4)
const { chromium } = require("playwright");
const { spawn, execFileSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const root = path.join(__dirname, "..");
const port = Number(process.env.PORT || 8796);
const url = "http://127.0.0.1:" + port;
const shots = process.env.TEST_OUTPUT || path.join(root, "test-results");
const wrangler = process.env.WRANGLER ? [process.env.WRANGLER] : ["npx", "--yes", "wrangler@4"];
const state = fs.mkdtempSync(path.join(os.tmpdir(), "study-"));
const sh = (...args) =>
  execFileSync(wrangler[0], [...wrangler.slice(1), ...args], { cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], env: { ...process.env, CI: "1" } });
const query = (sql) =>
  JSON.parse(sh("d1", "execute", "speechably-local", "--local", "--persist-to", state, "--json", "--command", sql))[0].results;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// A short mono WAV, standing in for the clips that ship with the model pack.
function tone(seconds) {
  const n = seconds * 16000, b = Buffer.alloc(44 + n * 2);
  b.write("RIFF", 0); b.writeUInt32LE(36 + n * 2, 4); b.write("WAVEfmt ", 8); b.writeUInt32LE(16, 16);
  b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(16000, 24); b.writeUInt32LE(32000, 28);
  b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write("data", 36); b.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(3000 * Math.sin(i / 8)), 44 + i * 2);
  return b;
}
const t = (unhappy, neutral, happy) => ({ unhappy, neutral, happy });
const text = "This is one short test line";
const row = (i, more) => ({
  start: i * 4, end: i * 4 + 3, text: text + " number " + i, n_words: 8, status: "congruent", outcome: "match", mismatch_score: -0.9,
  tone: t(0, 0.05, 0.95), word_tone: t(0, 0.05, 0.95), voice: { valence: 0.6, arousal: 0.5, dominance: 0.5 },
  words: { valence: 0.8, arousal: 0.6, dominance: 0.5 }, voice_reliability: 1,
  voice_raw: { valence: 0.6, arousal: 0.5, dominance: 0.5 }, prosody: { snr_db: 30 }, ...more,
});
const flagged = (i, rank, score) => row(i, {
  outcome: "mismatch", mismatch_score: score, rank, strength: score > 0.879 ? "strong" : "possible", tone: t(0.95, 0.05, 0),
  conflict: { type: "sour_on_positive", message: "Your words sound positive, but your voice may not." },
});
const rows = [row(0), flagged(1, 1, 0.7), row(2, { status: "incongruent", p_incongruent: 0.8 }), flagged(3, 0, 0.93), row(4), flagged(5, 2, 0.5), flagged(6, 3, 0.4), flagged(7, 4, 0.3), row(8, { outcome: "unsure", mismatch_score: 0.1 })];

async function main() {
  fs.mkdirSync(shots, { recursive: true });
  const seed = [];
  for (const [kind, truth, id] of [["known", "fits", "e2ekf"], ["known", "off", "e2eko"], ["pick", null, "e2ep"], ["random", null, "e2er"]])
    seed.push(`INSERT INTO clips(id,seq,kind,truth,why,score,old_flag,text,source) VALUES('${id}',0,'${kind}',${truth ? `'${truth}'` : "NULL"},${truth ? "'The reason.'" : "NULL"},0.5,0,'Clip ${id}','test');`);
  const file = path.join(state, "seed.sql");
  fs.writeFileSync(file, seed.join("\n"));
  sh("d1", "migrations", "apply", "speechably-local", "--local", "--persist-to", state);
  sh("d1", "execute", "speechably-local", "--local", "--persist-to", state, "--file", file);
  const server = spawn(wrangler[0], [...wrangler.slice(1), "dev", "--local", "--ip", "127.0.0.1", "--port", String(port), "--persist-to", state,
    "--var", "STUDY:main", "--var", "SHARING:on", "--var", "COACH_TEST:on"], { cwd: root, stdio: "pipe", detached: true, env: { ...process.env, CI: "1" } });
  let log = "";
  server.stdout.on("data", (d) => (log += d));
  server.stderr.on("data", (d) => (log += d));
  const browser = await chromium.launch({ headless: true, channel: process.env.STUDIO_BROWSER || undefined, args: ["--autoplay-policy=no-user-gesture-required"] });
  const errors = [];
  try {
    for (let i = 0; ; i++) {
      if (await fetch(url + "/api/auth-config").then((r) => r.ok).catch(() => false)) break;
      if (i > 60) throw Error("Server did not start\n" + log.slice(-2000));
      await sleep(500);
    }
    const visit = async (options = {}) => {
      const context = await browser.newContext({ viewport: { width: 1200, height: 900 }, ...options });
      const page = await context.newPage();
      page.setDefaultTimeout(15000);
      page.on("pageerror", (e) => errors.push(e.message));
      await page.route("**/inference.js", (r) => r.fulfill({ contentType: "text/javascript",
        headers: { "cross-origin-embedder-policy": "require-corp", "cross-origin-resource-policy": "same-origin" },
        body: `onmessage=(e)=>postMessage(e.data.transcribeOnly?{rows:[],device:"test",timings:{},elapsedMs:1}:{rows:${JSON.stringify(rows)},duration:38,timings:{},elapsedMs:1,version:"tone-1"})` }));
      await page.route("**/models/clips/*.mp3", (r) => r.fulfill({ contentType: "audio/wav", body: tone(0.6) }));
      await page.route("https://huggingface.co/**", (r) => r.abort());
      return page;
    };
    const fits = async (page, name) => {
      await page.screenshot({ path: path.join(shots, name + ".png"), fullPage: true });
      assert.ok(await page.evaluate(() => document.body.scrollWidth <= window.innerWidth), name + " is wider than the screen");
    };
    const skipAhead = async (page) => {
      await page.getByRole("button", { name: "Play clip" }).click();
      await page.getByRole("button", { name: "Something's off" }).and(page.locator(":enabled")).waitFor();
    };
    // Visit until both pages of the split have been seen.
    let tutorial, sample;
    for (let i = 0; i < 40 && !(tutorial && sample); i++) {
      const page = await visit();
      await page.goto(url);
      await page.locator(".listen, .workspace").first().waitFor();
      if ((await page.locator(".listen").count()) && !tutorial) tutorial = page;
      else if ((await page.locator(".workspace").count()) && !sample) sample = page;
      else await page.context().close();
    }
    assert.ok(tutorial && sample, "both versions appear");

    // Tutorial: answers are locked until the clip is heard; everyday clips give no verdict.
    const page = tutorial;
    assert.ok(await page.getByRole("button", { name: "It fits" }).isDisabled());
    await fits(page, "tutorial");
    for (let i = 0; i < 4; i++) {
      await page.getByText(`Clip ${i + 1} of 4`).waitFor();
      await skipAhead(page);
      await page.getByRole("button", { name: "Something's off" }).click();
      await page.locator(".verdict").waitFor();
      assert.ok(await page.evaluate(() => document.activeElement.matches(".outcome")), "focus follows the answer");
      assert.equal(await page.locator(".outcome").evaluate((e) => getComputedStyle(e).backgroundColor), "rgba(0, 0, 0, 0)", "no warning box around an answer");
      assert.equal(await page.getByText("The reason.").count(), i < 2 ? 1 : 0);
      if (i === 0) await fits(page, "tutorial-answer");
      await page.getByRole("button", { name: i < 3 ? "Next clip" : "Finish" }).click();
    }
    await page.getByRole("heading", { name: "Now check your own voice" }).waitFor();
    await page.setViewportSize({ width: 390, height: 844 });
    await fits(page, "tutorial-done-mobile");
    await page.reload();
    await page.locator(".workspace").waitFor(); // the tutorial is not repeated
    assert.equal(query("SELECT count(*) n FROM answers WHERE source='tutorial'")[0].n, 4);

    // Sharing: nothing preselected, yes needs the adult box.
    await page.goto(url + "/new");
    const yes = page.getByRole("button", { name: "Yes, share lines I rate" });
    assert.ok(await yes.isDisabled());
    assert.ok(!(await page.getByRole("checkbox").isChecked()));
    await fits(page, "share-choice-mobile");
    await page.setViewportSize({ width: 1200, height: 900 });
    await page.getByRole("checkbox").check();
    await yes.click();
    await page.getByText("Only lines you rate are shared").waitFor();

    // Own talk: up to four lines before any label is shown.
    const analyze = async (p) => {
      await p.locator("input[type=file]").setInputFiles(path.join(root, "public", "sample.mp3"));
      await p.getByRole("button", { name: "Analyze recording" }).click();
      await p.waitForURL("**/analysis/*").catch(async (e) => {
        throw Error("Analysis did not finish: " + (await p.locator("fieldset .main, [role=alert]").allInnerTexts()).join(" | "), { cause: e });
      });
    };
    await analyze(page);
    await page.getByText("Line 1 of 4").waitFor();
    assert.equal(await page.locator(".badge").count(), 0, "no labels before the answers");
    await fits(page, "own-check");
    for (let i = 0; i < 2; i++) {
      await page.getByText(`Line ${i + 1} of 4`).waitFor();
      await page.getByRole("button", { name: "Play clip" }).click();
      const off = page.getByRole("button", { name: "Something's off" });
      await page.waitForFunction(() => ![...document.querySelectorAll(".listen .row button")][1].disabled);
      await off.click();
    }
    await page.getByText("Line 3 of 4").waitFor();
    await page.goto(url + "/history");
    await page.getByText("ready to open").waitFor();
    assert.equal(await page.getByText("to review").count(), 0, "the count is hidden until the lines are rated");
    await page.goBack();
    await page.getByText("Line 3 of 4").waitFor(); // continues, so nothing is asked or shared twice
    await page.getByRole("button", { name: "Skip to my results" }).click();
    await page.locator(".workspace").waitFor();
    assert.deepEqual(await page.locator(".jump .badge").allInnerTexts(),
      ["Matched", "Possible mismatch", "Matched", "Strong mismatch", "Matched", "Possible mismatch", "Weaker flag", "Weaker flag", "Can't tell"]);
    await page.getByRole("button", { name: /Show 2 more tone flags/ }).click();
    assert.equal(await page.getByText("Weaker flag").count(), 0);
    await fits(page, "results");
    await page.reload();
    await page.locator(".workspace").waitFor(); // the check is asked once
    assert.equal(query("SELECT count(*) n FROM answers WHERE source='own'")[0].n, 2);
    const own = query("SELECT talk,signals FROM answers WHERE source='own'"), talks = query("SELECT talk,counts FROM talks");
    assert.equal(talks.length, 1);
    assert.ok(own.every((a) => a.talk === talks[0].talk && Object.keys(JSON.parse(a.signals)).length === 12), JSON.stringify(own));
    assert.deepEqual(JSON.parse(talks[0].counts), { lines: 9, unclear: 1, new_flags: 5, old_flags: 1, both_flags: 0, plain_lines: 2, seconds: 35 });
    const shares = query("SELECT bytes,data,donor FROM shares");
    assert.equal(shares.length, 2, "only the two rated lines were shared");
    for (const s of shares) assert.equal(s.bytes, 44 + 3 * 32000);
    const code = await page.evaluate(() => JSON.parse(localStorage.getItem("speechably.share")).donor);
    assert.ok(!JSON.stringify(shares).includes(code));
    assert.ok(!JSON.stringify([query("SELECT * FROM answers"), query("SELECT * FROM talks")]).includes("short test line"), "no words in the study");
    const names = query("SELECT name,detail FROM events").map((e) => e.name + (e.detail ? " " + e.detail : ""));
    assert.ok(names.includes("check_shown new:2 old:1 random:1") && names.includes("tutorial_done") && names.includes("analysis_done"), names.join());

    // Reactions in the results: thumbs for a claim, a question where the app could not tell.
    const feedback = page.locator(".feedback");
    await page.locator(".jump").nth(3).click();
    await feedback.getByText("We heard a mismatch. Do you agree?").waitFor();
    await feedback.getByRole("button", { name: "No", exact: true }).click();
    await feedback.getByRole("button", { name: "It fit" }).click();
    await feedback.locator('[aria-pressed="true"]').nth(1).waitFor();
    await fits(page, "feedback");
    await page.locator(".jump").nth(8).click();
    await feedback.getByText("We couldn't tell").waitFor();
    assert.equal(await feedback.getByRole("button", { name: "Yes", exact: true }).count(), 0, "no thumbs on Can't tell");
    await feedback.getByRole("button", { name: "Something's off" }).click();
    await feedback.getByText("Thanks.").waitFor();
    await page.setViewportSize({ width: 390, height: 844 });
    await fits(page, "feedback-mobile");
    await page.setViewportSize({ width: 1200, height: 900 });
    await page.reload();
    await page.locator(".jump").nth(3).click();
    assert.equal(await feedback.locator('[aria-pressed="true"]').count(), 2, "the reaction is remembered");
    await feedback.getByRole("button", { name: "Yes", exact: true }).click();
    await feedback.locator('[aria-label="Yes"][aria-pressed="true"]').waitFor();
    const reactions = query("SELECT label,vote,heard,played,signals FROM feedback ORDER BY label");
    assert.deepEqual(reactions.map((f) => [f.label, f.vote, f.heard]), [["strong", "agree", null], ["unsure", null, "off"]]);
    assert.ok(!JSON.stringify(query("SELECT * FROM feedback")).includes("short test line"), "no words with a reaction");
    assert.equal(query("SELECT count(*) n FROM shares")[0].n, 2, "a reaction never uploads audio");
    assert.equal(query("SELECT count(*) n FROM answers WHERE source='own'")[0].n, 2, "reactions stay out of the study's answers");

    // A fast stretch gets its own chip and question, next to the tone label. Quick words, same talk.
    const quick = async (n) => page.evaluate(async (n) => {
      const db = await new Promise((r) => { const q = indexedDB.open("speechably-studio"); q.onsuccess = () => r(q.result); });
      const tx = db.transaction("reviews", "readwrite");
      await new Promise((done) => {
        tx.oncomplete = done;
        tx.objectStore("reviews").openCursor().onsuccess = ({ target: { result: at } }) => {
          if (!at) return;
          at.value.rows.forEach((row) => (row.text = Array(n).fill("word").join(" ")));
          at.update(at.value);
          at.continue();
        };
      });
      db.close();
    }, n);
    await quick(18);
    await page.reload();
    await page.locator(".jump").nth(4).click();
    assert.equal(await page.locator(".jump").nth(4).innerText().then((t) => /Matched[\s\S]*Fast stretch/.test(t)), true, "both chips");
    assert.equal(await feedback.count(), 2);
    await feedback.nth(1).getByText("Does this part feel too fast?").waitFor();
    await feedback.nth(1).getByRole("button", { name: "No", exact: true }).click();
    await feedback.nth(1).getByText("Thanks.").waitFor();
    const [fast] = query("SELECT vote,seconds,signals FROM feedback WHERE label='fast'");
    assert.equal(fast.vote, "disagree");
    assert.ok(fast.seconds >= 15 && JSON.parse(fast.signals).n_words >= 72, JSON.stringify(fast));
    await fits(page, "fast");
    await quick(8);
    query("DELETE FROM feedback WHERE label='fast'");
    await page.reload();

    // The coach A/B test: same page in both groups, only one gets the notes, and no words are stored.
    const coach = async (p, arm) => {
      const code = await p.evaluate(() => JSON.parse(localStorage.getItem("speechably.study")).session);
      query(`INSERT INTO coach_people(trial,arm,created) VALUES('${code}','${arm}',1)`);
      const asked = [];
      let fail = false;
      await p.route("https://generativelanguage.googleapis.com/**", (r) => {
        asked.push(r.request().postDataJSON().system_instruction.parts[0].text);
        if (fail) return r.fulfill({ status: 503, body: "" });
        const has = asked.at(-1).includes("STUDIES");
        return r.fulfill({ json: { candidates: [{ content: { parts: [{ text: has ? "FITS: 1\n\nTry this [1]." : "Try this." }] } }] } });
      });
      await p.goto(url + "/settings");
      await p.getByLabel("API key for this tab").fill("local-test-only");
      await p.getByRole("button", { name: "Save", exact: true }).click();
      await p.getByRole("link", { name: "Review", exact: true }).click();
      await p.getByRole("button", { name: "Coach", exact: true }).click();
      await p.getByText("comparing two versions of this coach").waitFor();
      const intro = await p.locator(".coach > p").allInnerTexts();
      const ask = async (words) => {
        await p.getByLabel("Message coach").fill(words);
        await p.getByRole("button", { name: "Send", exact: true }).click();
      };
      await ask("How do I calm my nerves before a presentation?");
      await p.getByRole("group", { name: "Was this reply helpful?" }).waitFor();
      assert.equal(asked[0].includes("STUDIES"), arm === "notes");
      assert.equal(await p.locator("a.source").count(), arm === "notes" ? 1 : 0);
      await p.getByRole("button", { name: "Not helpful", exact: true }).click();
      await p.locator('[aria-label="Not helpful"][aria-pressed="true"]').waitFor();
      await p.getByRole("button", { name: "Helpful", exact: true }).click();
      await p.locator('[aria-label="Helpful"][aria-pressed="true"]').waitFor();
      await fits(p, "coach-" + arm);
      fail = true;
      await ask("And my slides?");
      await p.getByText("Gemini unavailable").waitFor();
      await sleep(300);
      const stored = query(`SELECT position,ok,cited,vote,model,version FROM coach_replies WHERE trial='${code}' ORDER BY position`);
      assert.deepEqual(stored, [
        { position: 0, ok: 1, cited: arm === "notes" ? 1 : 0, vote: "up", model: "gemini-3.5-flash-lite", version: "coach-2" },
        { position: 1, ok: 0, cited: 0, vote: null, model: null, version: "coach-2" },
      ]);
      return intro;
    };
    assert.deepEqual(await coach(page, "notes"), await coach(sample, "plain"), "both groups see the same page");
    assert.ok(!/nerves|slides|Try this/.test(JSON.stringify(query("SELECT * FROM coach_replies"))), "no words from the coach");

    // Deleting shared clips and leaving the study.
    page.on("dialog", (d) => d.accept());
    await page.goto(url + "/settings");
    await fits(page, "settings");
    await page.getByRole("button", { name: "Delete my shared clips" }).click();
    await page.getByText("2 clips deleted").waitFor();
    assert.equal(query("SELECT count(*) n FROM shares")[0].n, 0);
    await page.getByRole("button", { name: "Leave and delete my answers" }).click();
    await page.getByText("Your study answers were deleted").waitFor();
    assert.equal(query("SELECT count(*) n FROM answers")[0].n, 0);
    assert.equal(query("SELECT count(*) n FROM feedback")[0].n, 0);
    assert.equal(query("SELECT count(*) n FROM coach_replies")[0].n, 2, "only this person's coach data is gone");

    // The sample group: same app, says no to sharing, nothing is uploaded.
    await fits(sample, "sample");
    await sample.goto(url + "/new");
    await sample.getByRole("button", { name: /No, keep my audio/ }).click();
    await sample.getByText("Audio stays on this device.").waitFor();
    const sent = [];
    sample.on("request", (r) => r.method() === "POST" && sent.push(new URL(r.url()).pathname));
    await analyze(sample);
    await sample.getByText("Line 1 of 4").waitFor();
    await sample.getByRole("button", { name: "Play clip" }).click();
    await sample.waitForFunction(() => ![...document.querySelectorAll(".listen .row button")][1].disabled);
    await sample.getByRole("button", { name: "It fits" }).click();
    await sample.getByText("Line 2 of 4").waitFor();
    assert.ok(sent.includes("/api/study/answer") && !sent.includes("/api/share"), sent.join());
    await sample.reload();
    await sample.getByText("Line 2 of 4").waitFor();
    await sample.getByRole("button", { name: "Don't count me" }).click();
    await sample.waitForFunction(() => JSON.parse(localStorage.getItem("speechably.study"))?.out === true);
    await sample.reload();
    await sample.locator(".workspace").waitFor(); // leaving ends the check

    // A failed upload is reported, also when it was the last line.
    await sample.goto(url + "/settings");
    await sample.evaluate(() => localStorage.setItem("speechably.share", "null"));
    await sample.goto(url + "/new");
    await sample.getByRole("checkbox").check();
    await sample.getByRole("button", { name: "Yes, share lines I rate" }).click();
    await sample.route("**/api/share", (r) => r.fulfill({ status: 503, contentType: "application/json", body: '{"error":"down"}' }));
    await analyze(sample);
    for (let i = 0; i < 4; i++) {
      await sample.getByText(`Line ${i + 1} of 4`).waitFor();
      await sample.getByRole("button", { name: "Play clip" }).click();
      await sample.waitForFunction(() => ![...document.querySelectorAll(".listen .row button")][1].disabled);
      await sample.getByRole("button", { name: "It fits" }).click();
    }
    await sample.getByText("4 lines could not be shared").waitFor();
    // Stopping works even when the browser can no longer save anything.
    await sample.goto(url + "/settings");
    await sample.evaluate(() => { Storage.prototype.setItem = () => { throw Error("full"); }; });
    await sample.getByRole("button", { name: "Stop sharing" }).click();
    await sample.getByText("Voice sharing is off").waitFor();
    assert.equal(await sample.evaluate(() => localStorage.getItem("speechably.share")), null);

    // A browser that cannot store anything gets the sample, and no trial is started for it.
    const already = query("SELECT count(*) n FROM trials")[0].n;
    const full = await visit();
    await full.addInitScript(() => { Storage.prototype.setItem = () => { throw Error("full"); }; });
    await full.goto(url);
    await full.locator(".workspace").waitFor();
    assert.equal(query("SELECT count(*) n FROM trials")[0].n, already);

    // With the study and sharing off: results open directly and nothing is asked or sent.
    const off = await visit();
    const posts = [];
    off.on("request", (r) => r.method() === "POST" && posts.push(new URL(r.url()).pathname));
    await off.route("**/api/auth-config", (r) => r.fulfill({ contentType: "application/json", body: '{"mode":"cloudflare","google_enabled":false,"study":null,"sharing":false,"shared_clips":false}' }));
    await off.goto(url);
    await off.locator(".workspace").waitFor();
    await off.goto(url + "/new");
    await off.locator("input[type=file]").waitFor({ state: "attached" });
    assert.equal(await off.locator(".share").count(), 0);
    await analyze(off);
    await off.locator(".workspace").waitFor();
    await off.reload();
    await off.locator(".workspace").waitFor();
    assert.deepEqual(posts, []);

    // A clip that does not load can be skipped, and leaving the tutorial opens the sample.
    let broken;
    for (let i = 0; i < 40 && !broken; i++) {
      const p = await visit();
      await p.route("**/models/clips/*.mp3", (r) => r.fulfill({ status: 404, body: "" }));
      await p.goto(url);
      await p.locator(".listen, .workspace").first().waitFor();
      if (await p.locator(".listen").count()) broken = p;
      else await p.context().close();
    }
    await broken.getByText("could not be loaded").waitFor();
    await broken.getByRole("button", { name: "Skip this clip" }).click();
    await broken.getByText("Clip 2 of 4").waitFor();
    await broken.getByRole("button", { name: "Skip to the sample review" }).click();
    await broken.locator(".workspace").waitFor();

    // A browser that asks not to be tracked is never counted.
    const before = query("SELECT count(*) n FROM trials")[0].n;
    const quiet = await visit();
    await quiet.addInitScript(() => Object.defineProperty(navigator, "globalPrivacyControl", { value: true }));
    await quiet.goto(url);
    await quiet.locator(".workspace").waitFor();
    assert.equal(query("SELECT count(*) n FROM trials")[0].n, before);
    await quiet.goto(url + "/privacy");
    await fits(quiet, "privacy");
    assert.deepEqual(errors, []);
    console.log("PASS tutorial, split, own lines, reactions, coach A/B test, sharing, deletion, opt-out");
  } finally {
    await browser.close();
    try { process.kill(-server.pid); } catch {}
    fs.rmSync(state, { recursive: true, force: true });
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
