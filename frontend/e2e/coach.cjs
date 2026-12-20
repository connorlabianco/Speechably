const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    headless: true,
    channel: process.env.STUDIO_BROWSER || "msedge",
  });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(12000);
    const base = process.env.STUDIO_URL || "http://127.0.0.1:8797";
    await page.addInitScript(() => {
      window.SpeechRecognition = class {
        start() {
          window.latestMic = this;
          this.onstart();
        }
        abort() {
          this.onend();
        }
      };
      Object.defineProperty(window, "speechSynthesis", {
        value: {
          speak(u) {
            window.lastReply = u;
          },
          cancel() {},
        },
      });
      window.SpeechSynthesisUtterance = class {
        constructor(text) {
          this.text = text;
        }
      };
    });
    let requests = 0;
    await page.route(
      "https://generativelanguage.googleapis.com/**",
      (route) => {
        requests++;
        return route.fulfill({
          status: requests === 1 ? 429 : 200,
          json: {
            candidates: [
              { content: { parts: [{ text: "Pause at the end." }] } },
            ],
          },
        });
      },
    );
    await page.goto(base + "/settings");
    const btn = (name) => page.getByRole("button", { name, exact: true });
    await page.getByLabel("API key for this tab").fill("local-test-only");
    await btn("Save").click();
    await page.locator('nav a[href="/practice"]').click();
    await btn("Start voice").click();
    await page.getByText("Listening", { exact: true }).waitFor();
    await page.evaluate(() =>
      window.latestMic.onerror({ error: "not-allowed" }),
    );
    await page.getByText(/Microphone permission denied/).waitFor();
    await page.getByLabel("Message coach").fill("Help me practice");
    await btn("Send").click();
    await page.getByText(/usage limit reached/).waitFor();
    await btn("Send").click();
    await page.getByText(/Pause at the end/).waitFor();
    await btn("Start voice").click();
    await page.evaluate(() =>
      window.latestMic.onresult({ results: [[{ transcript: "What next?" }]] }),
    );
    await page.getByText("Speaking", { exact: true }).waitFor();
    await page.evaluate(() => window.lastReply.onend());
    await page.getByText("Listening", { exact: true }).waitFor();
    await btn("Stop").click();
    await page.getByText("Ready", { exact: true }).waitFor();
    assert.equal(requests, 3);
    await btn("Save to device").click();
    await page.getByText("View saved practice").click();
    await page.getByText(/2 responses/).waitFor();
    await page.reload();
    await page.getByText(/2 responses/).waitFor();
    await page.getByText("Back to library").click();
    page.once("dialog", (d) => d.accept());
    await btn("Delete").click();
    await page.getByText("Practice conversations").waitFor({ state: "hidden" });
    console.log(
      "PASS denied microphone, quota, text retry, voice turn, resume and stop. All providers mocked.",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
