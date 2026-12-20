// Browser smoke test that needs no model pack: the built app is cross-origin isolated (so the models
// get WebAssembly threads), every module the inference worker imports resolves, and the bundled
// fusion code scores a known row in a real browser.
//   npm run build && node local.cjs &  node e2e/isolation.cjs
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const url = process.env.STUDIO_URL || "http://127.0.0.1:8798";

(async () => {
  const browser = await chromium.launch({ headless: true, channel: process.env.STUDIO_BROWSER || undefined });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    const res = await page.goto(url + "/");
    const h = res.headers();
    assert.equal(h["cross-origin-opener-policy"], "same-origin");
    assert.ok(["require-corp", "credentialless"].includes(h["cross-origin-embedder-policy"]));
    const out = await page.evaluate(async () => {
      const isolated = self.crossOriginIsolated;
      // The worker's static imports (ORT, Transformers.js, scoring, audio, fusion) load before any message.
      const workerOk = await new Promise((resolve) => {
        const w = new Worker("/inference.js", { type: "module" });
        const done = (ok, why) => { w.terminate(); resolve({ ok, why }); };
        w.onerror = (e) => done(false, e.message || "worker error");
        w.onmessageerror = () => done(false, "message error");
        setTimeout(() => done(true), 4000);
      });
      const loader = await fetch("/ort-wasm-simd-threaded.jsep.mjs");
      const { fuse } = await import("/fusion.mjs");
      const calibration = await (await fetch("/calibration.json")).json();
      const row = { start: 0, end: 2, text: "I am so happy for you, this is wonderful news.", n_words: 10,
        words: { valence: 0.9, arousal: 0.6, dominance: 0.6, confidence: 0.85, lexical_intensity: 0.8 },
        voice_raw: { arousal: 0.2, dominance: 0.3, valence: 0.15 },
        prosody: { speech_ratio: 0.95, snr_db: 30, clipping: 0 } };
      const [fused] = fuse([row], calibration);
      return { isolated, workerOk, loader: [loader.status, loader.headers.get("content-type")],
        status: fused.status, type: fused.conflict?.type ?? null };
    });
    console.log(JSON.stringify(out));
    assert.equal(out.isolated, true, "page is not cross-origin isolated");
    assert.equal(out.workerOk.ok, true, "inference worker failed to load: " + out.workerOk.why);
    assert.equal(out.loader[0], 200);
    assert.match(out.loader[1], /javascript/);
    // Upbeat words over a flat, low-valence voice (same result as the Node fusion tests).
    assert.equal(out.status, "incongruent");
    assert.equal(out.type, "possible_sarcasm");
    assert.deepEqual(errors, []);
    console.log("isolation smoke test passed");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
