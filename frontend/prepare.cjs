const fs = require("fs"),
  crypto = require("crypto");
async function prepare() {
  for (const [filename, remote, sha] of [
    [
      "transformers.min.js",
      "transformers.min.js",
      "aa5002b70e789798da263f5f99c62bd3e8fcd0c119258a493c40c180648365fa",
    ],
    [
      "transformers.wasm",
      "ort-wasm-simd-threaded.jsep.wasm",
      "c46655e8a94afc45338d4cb2b840475f88e5012d524509916e505079c00bfa39",
    ],
  ]) {
    const path = "public/" + filename;
    const buf = fs.existsSync(path)
      ? fs.readFileSync(path)
      : Buffer.from(
          await (
            await fetch(
              "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/" +
                remote,
            )
          ).arrayBuffer(),
        );
    if (crypto.createHash("sha256").update(buf).digest("hex") !== sha)
      throw Error("Unexpected asset " + filename);
    fs.writeFileSync(path, buf);
  }
  for (const file of [
    "ort.all.min.mjs",
    "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.jsep.wasm",
  ])
    fs.copyFileSync(
      "node_modules/onnxruntime-web/dist/" + file,
      "public/" + file,
    );
}
prepare().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
