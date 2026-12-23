// The coach on a review: full transcript, sources, citation check, past talks. Gemini is mocked.
// SEARCH_MODEL=real downloads the search model from Hugging Face; otherwise it is blocked and
// the keyword fallback is tested.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const real = process.env.SEARCH_MODEL === "real";
(async () => {
  const browser = await chromium.launch({
    headless: true,
    channel: process.env.STUDIO_BROWSER || "msedge",
  });
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 1000 } });
    const page = await context.newPage();
    page.setDefaultTimeout(60000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    const base = process.env.STUDIO_URL || "http://127.0.0.1:8797";
    let tries = 0;
    if (!real)
      await context.route(/huggingface\.co|hf\.co/, (r) => {
        if (r.request().url().endsWith("/config.json")) tries++;
        return r.abort();
      });
    const sent = [];
    let reply = "FITS: 1\n\nSay it with excitement [1]. Invented claim [42].";
    await context.route("https://generativelanguage.googleapis.com/**", (route) => {
      sent.push(route.request().postDataJSON());
      return route.fulfill({
        json: { candidates: [{ content: { parts: [{ text: reply }] } }] },
      });
    });
    let vectors = 0;
    await page.exposeFunction("sawVectors", () => vectors++);
    await page.addInitScript(() => {
      const Real = window.Worker;
      window.Worker = class extends Real {
        constructor(...a) {
          super(...a);
          this.addEventListener("message", (e) => {
            if (e.data.vectors) window.sawVectors();
            if (e.data.error) console.log("search worker: " + e.data.error);
          });
        }
      };
    });
    page.on("console", (m) => m.text().startsWith("search worker") && console.log(m.text()));
    await page.goto(base + "/settings");
    await page.getByLabel("API key for this tab").fill("local-test-only");
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await page.evaluate(async () => {
      const db = await new Promise((ok, no) => {
        const r = indexedDB.open("speechably-studio", 2);
        r.onupgradeneeded = () => {
          for (const s of ["reviews", "media"])
            if (!r.result.objectStoreNames.contains(s)) r.result.createObjectStore(s);
          if (!r.result.objectStoreNames.contains("conversations"))
            r.result.createObjectStore("conversations", { keyPath: "id" });
        };
        r.onsuccess = () => ok(r.result);
        r.onerror = () => no(r.error);
      });
      const talk = (name, n, date, text) => ({
        name, date, duration: n * 3, warnings: [], engine: "Browser",
        rows: Array.from({ length: n }, (_, i) => ({ text: text(i), start: i * 3, end: i * 3 + 3 })),
      });
      const tx = db.transaction("reviews", "readwrite");
      tx.objectStore("reviews").put(talk("Long talk", 300, "2026-12-20T10:00:00Z", (i) => "Sentence number " + i + " of the talk"), "long-talk");
      tx.objectStore("reviews").put(talk("Old pitch", 8, "2026-11-02T10:00:00Z", (i) => i === 5 ? "Before a presentation I calm my nerves" : "Some other words here"), "old-pitch");
      await new Promise((ok) => (tx.oncomplete = ok));
      db.close();
    });
    await page.evaluate(() => {
      window.history.pushState({}, "", "/analysis/long-talk");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    await page.getByRole("button", { name: "Coach", exact: true }).click();
    const ask = async (text) => {
      const n = sent.length;
      await page.getByLabel("Message coach").fill(text);
      await page.getByRole("button", { name: "Send", exact: true }).click();
      await page.waitForFunction(
        (k) => document.querySelectorAll(".feed p").length === k, (n + 1) * 2);
      return sent[n].system_instruction.parts[0].text;
    };
    const t = Date.now();
    const first = await ask("How can I calm my nerves before a presentation?");
    console.log("first answer after", Date.now() - t, "ms");
    assert.match(first, /all 300 lines/);
    assert.match(first, /Sentence number 299 of the talk/);
    assert.match(first, /STUDIES\n\[1\] [^\n]+\n\[2\] [^\n]+\n\[3\] /);
    assert.doesNotMatch(first, /earlier talk/, "past talks stay out until chosen");
    assert.equal(vectors > 0, real, "search model " + (real ? "did not run" : "ran while blocked"));
    assert.doesNotMatch(await page.locator(".feed").innerText(), /FITS/);
    assert.match(await page.locator(".feed p").nth(1).innerText(), /excitement \[1\]\. Invented claim\./);
    const links = page.locator(".feed a.source");
    assert.equal(await links.count(), 1);
    assert.match(await links.first().getAttribute("href"), /^https:\/\/doi\.org\//);
    await page.getByLabel(/Use my past talks \(1\)/).check();
    reply = "You rushed before [4].";
    const second = await ask("Did I calm my nerves in an earlier presentation?");
    assert.match(second, /\[4\] The speaker's earlier talk "Old pitch"/);
    assert.match(second, /Before a presentation I calm my nerves/);
    assert.equal(sent[1].contents[1].parts[0].text, "Say it with excitement. Invented claim.");
    assert.equal(await links.nth(1).getAttribute("href"), "/analysis/old-pitch");
    if (process.env.TEST_OUTPUT)
      await page.screenshot({ path: process.env.TEST_OUTPUT + "/coach.png" });
    await page.setViewportSize({ width: 390, height: 844 });
    if (process.env.TEST_OUTPUT)
      await page.locator(".coach").screenshot({ path: process.env.TEST_OUTPUT + "/coach-phone.png" });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (!real) assert.ok(tries >= 2, "a failed download is tried again");
    assert.deepEqual(errors, []);
    console.log("PASS full transcript, sources, citation check, past talks opt-in" + (real ? ", search model." : ", keyword fallback."));
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
