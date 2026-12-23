const { chromium } = require("playwright");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const url = process.env.STUDIO_URL || "http://127.0.0.1:8797";
const output = process.env.TEST_OUTPUT || "test-results";
fs.mkdirSync(output, { recursive: true });
async function check() {
  const browser = await chromium.launch({
    channel: process.env.STUDIO_BROWSER || "msedge",
    headless: true,
    args: [
      "--disable-gpu",
      "--use-fake-device-for-media-stream",
      "--use-fake-ui-for-media-stream",
    ],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1390, height: 990 },
    });
    const errors = [];
    page.setDefaultTimeout(12000);
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    page.on("console", (m) => {
      if (["error", "warning"].includes(m.type()))
        console.log(m.text().slice(0, 180));
    });
    page.on("requestfailed", (r) => {
      if (!r.failure()?.errorText.includes("ABORTED"))
        errors.push(r.url().slice(0, 100) + " " + r.failure()?.errorText);
    });
    page.on("worker", (w) =>
      w.on("close", () => console.log("worker stopped")),
    );
    const btn = (name) => page.getByRole("button", { name, exact: true });
    const shot = async (name) => {
      await page.screenshot({
        path: path.join(output, name + ".png"),
        fullPage: true,
      });
      assert.equal(
        await page.evaluate(
          () => document.body.scrollWidth <= window.innerWidth,
        ),
        true,
        name,
      );
    };
    await page.goto(url);
    await page.waitForSelector(".wave path", { state: "attached" });
    await shot("review");
    assert.equal(await page.locator(".selected time").innerText(), "0:14");
    await page.getByLabel("Playback speed").selectOption("2");
    await btn("Replay line").click();
    await page.waitForFunction(
      () =>
        document.querySelector("audio").paused &&
        document.querySelector("audio").currentTime > 20,
    );
    assert.equal(await page.locator(".selected time").innerText(), "0:14");
    await page.getByLabel("Playback speed").selectOption("1");
    await btn("Play").click();
    await page.waitForFunction(
      () => document.querySelector("audio").currentTime > 0.25,
    );
    await btn("Pause").click();
    await page.getByRole("searchbox").fill("thrilled");
    assert.equal(await page.locator(".line").count(), 1);
    await page.getByRole("searchbox").fill("");
    await page.getByRole("button", { name: /Flagged/ }).click();
    assert.equal(await page.locator(".line").count(), 1);
    await page.getByRole("button", { name: /Show all/ }).click();
    await btn("Analysis").click();
    await page.getByLabel("Chart dimension").selectOption("pace");
    await shot("analysis");
    await btn("Transcript").click();
    await page.locator(".export summary").click();
    const pending = page.waitForEvent("download");
    await btn("Subtitles (.srt)").click();
    assert.match(
      fs.readFileSync(await (await pending).path(), "utf8"),
      /00:00:14,095/,
    );
    await page.setViewportSize({ width: 390, height: 844 });
    await shot("mobile");
    await btn("Edit line 3").click();
    await page.getByLabel("Edit sentence").fill("This is a test sentence.");
    await btn("Save edit").click();
    await page.waitForURL("**/analysis/*");
    await page.reload();
    await page
      .getByText("This is a test sentence.", { exact: true })
      .first()
      .waitFor();
    await page.getByText("Library", { exact: true }).click();
    page.on("dialog", (d) => d.accept());
    await page.locator(".entry button").first().click();
    await page.getByText("No recordings yet").waitFor();
    await page.locator('nav a[href="/practice"]').click();
    await btn("Record with microphone").click();
    await btn("Stop recording").waitFor();
    await page.waitForTimeout(1000);
    await btn("Stop recording").click();
    await page.locator(".recorder audio").waitFor();
    await shot("practice");
    await page.getByText("New recording", { exact: true }).click();
    await page.locator("input[type=file]").setInputFiles({
      name: "empty.wav",
      mimeType: "audio/wav",
      buffer: Buffer.alloc(0),
    });
    await btn("Analyze recording").click();
    await page.getByRole("alert").waitFor();
    await shot("upload");
    console.log(
      "PASS review, playback, edit, export, history, mic, invalid upload",
    );
    if (process.env.WHISPER_DIR) {
      await page.route("https://huggingface.co/**", (route) => {
        const file = route.request().url().split("/").slice(7).join("/");
        console.log("model", file);
        if (!/^(onnx\/)?[\w.-]+\.(onnx|json)$/.test(file)) return route.abort();
        const dest = path.resolve(process.env.WHISPER_DIR, file);
        return fs.existsSync(dest)
          ? route.fulfill({
              path: dest,
              headers: { "access-control-allow-origin": "*" },
            })
          : route.fulfill({ status: 404 });
      });
      await page.locator("input[type=file]").setInputFiles("public/sample.mp3");
      await btn("Analyze recording").click();
      for (let i = 0; i < 90; i++) {
        await page.waitForTimeout(2000);
        if (page.url().includes("/analysis/")) break;
        const alert = await page.getByRole("alert").allTextContents();
        if (alert.length) throw Error(alert.join());
        if (i % 5 === 0)
          console.log(await page.locator("fieldset .main").innerText());
      }
      await page.waitForSelector(".line");
      console.log(
        "Whisper:",
        (await page.locator(".line").allTextContents()).join(" ").slice(0, 400),
      );
      assert.match(await page.locator(".lines").innerText(), /morning/i);
      await shot("whisper");
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
check().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
