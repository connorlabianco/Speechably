const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const root = path.resolve(process.argv[2] || "public/models");
function check(condition, label) {
  if (!condition) throw Error("Invalid browser model pack: " + label);
}
const json = (file) =>
  JSON.parse(fs.readFileSync(path.join(root, file), "utf8"));
// Everything in the pack becomes public, so the study's answer key must never be in it.
check(!fs.readdirSync(root, { recursive: true }).some((f) => /\.(sql|csv|parquet)$/.test(f)), "contains private files");
for (const name of ["voice", "text"]) {
  const manifest = json(name + ".json");
  check(
    [...manifest.dims].sort().join(",") === "arousal,dominance,valence",
    name + " dimensions",
  );
  check(manifest.parts.length > 0, name + " chunks");
  if (name === "voice")
    check(manifest.tones?.join(",") === "unhappy,neutral,happy", "voice tone output (rebuild the pack)");
  if (name === "text") {
    check(
      Number.isInteger(manifest.maxLength) && manifest.maxLength > 0,
      "text maxLength",
    );
    json("tokenizer/tokenizer.json");
    json("tokenizer/tokenizer_config.json");
  }
  const hash = crypto.createHash("sha256");
  let size = 0;
  for (const part of manifest.parts) {
    check(/^[\w-]+\.bin$/.test(part.file), "chunk name");
    const file = path.join(root, part.file);
    check(
      part.bytes > 0 &&
        part.bytes <= 16 * 1024 * 1024 &&
        fs.statSync(file).size === part.bytes,
      part.file + " size",
    );
    const data = fs.readFileSync(file);
    check(
      crypto.createHash("sha256").update(data).digest("hex") === part.sha256,
      part.file + " hash",
    );
    hash.update(data);
    size += data.length;
  }
  const digest = hash.digest("hex");
  check(manifest.sha256 === digest, "assembled " + name);
  console.log(name, size, "bytes, SHA256", digest);
}
