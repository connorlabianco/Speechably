import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fuse } from "../public/fusion.mjs";
const read = (file) => JSON.parse(readFileSync(new URL(file, import.meta.url)));
test("browser probabilities, classifications and calibration match synthetic Python examples", () => {
  const c = read("../public/calibration.json");
  assert.deepEqual(c, read("../../backend/fusion_config.json"));
  const { rows, expected } = read("./fixture.json");
  const result = fuse(rows, c);
  for (const [i, r] of result.entries()) {
    assert.equal(r.status, expected[i].status);
    assert.ok(Math.abs(r.p_incongruent - expected[i].p_incongruent) < 0.00051);
    assert.deepEqual(r.voice, expected[i].voice);
  }
});
