import { pipeline, env } from "./transformers.min.js";
// Turns short texts into vectors for the coach's search. Nothing leaves the browser.
env.backends.onnx.wasm.wasmPaths = {
  wasm: new URL("/transformers.wasm", self.location).href,
};
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;
env.allowLocalModels = false;
const model = pipeline("feature-extraction", "Xenova/multi-qa-MiniLM-L6-cos-v1", {
  revision: "3c96c1df3fec9a98a5de76e80877c8bec18498f6",
  dtype: "q8",
  device: "wasm",
});
model.catch(() => {});
self.onmessage = async ({ data: { id, texts } }) => {
  try {
    const embed = await model;
    const vectors = [];
    for (const text of texts)
      vectors.push(
        (await embed(text, { pooling: "mean", normalize: true })).data.slice(),
      );
    postMessage({ id, vectors });
  } catch (e) {
    postMessage({ id, error: e.message || "Search model unavailable." });
  }
};
