// Loopback-only static preview. Run with "node local.cjs", no npm install required.
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const mime = {
  ".html": "text/html",
  ".css": "text/css",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".woff2": "font/woff2",
  ".mp3": "audio/mpeg",
  ".svg": "image/svg+xml",
  ".png": "image/png",
};
const port = Number(process.env.STUDIO_PORT || 8798);
const build = path.join(__dirname, "build");
const whisper = path.resolve(
  process.env.WHISPER_DIR || path.join(__dirname, "whisper"),
);
const pack = path.resolve(
  process.env.STUDIO_MODELS || path.join(build, "models"),
);
const offline = fs.existsSync(path.join(whisper, "config.json"));
const address = "127.0.0.1:" + port;
if (!fs.existsSync(path.join(build, "index.html")))
  throw Error("Run npm run build first");
function send(req, res) {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "no-referrer");
  res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  // Cross-origin isolation lets the in-browser models use WebAssembly threads (~2x faster).
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  const stop = (code) => res.writeHead(code).end();
  if (req.headers.host !== address || !["GET", "HEAD"].includes(req.method))
    return stop(403);
  const p = new URL(req.url, "http://" + address).pathname;
  if (p === "/api/auth-config" || p === "/api/user") {
    res.writeHead(200, { "Content-Type": "application/json" });
    return res.end(
      JSON.stringify(
        p.endsWith("user")
          ? null
          : { mode: "guest", edge: true, google_enabled: false, offline },
      ),
    );
  }
  if (p.startsWith("/api/")) return stop(404);
  let root = build,
    rel = p.slice(1);
  if (p.startsWith("/models/whisper/")) {
    root = whisper;
    rel = p.slice("/models/whisper/".length);
  } else if (p.startsWith("/models/")) {
    root = pack;
    rel = p.slice("/models/".length);
  }
  if (
    !/^[a-zA-Z0-9_.\/-]*$/.test(rel) ||
    rel.split("/").some((k) => k.startsWith("."))
  )
    return stop(400);
  if (root !== build && !/\.(bin|onnx|txt|json|mp3)$/.test(rel)) return stop(404);
  if (root === build && (!rel || !path.extname(rel))) rel = "index.html";
  const f = path.resolve(root, rel);
  if (!f.startsWith(root + path.sep)) return stop(400);
  const stat = fs.statSync(f, { throwIfNoEntry: false });
  if (!stat && (p === "/models/voice.json" || p === "/models/text.json")) {
    res.writeHead(200, { "Content-Type": "application/json" });
    return res.end("null");
  }
  if (
    !stat?.isFile() ||
    !fs.realpathSync(f).startsWith(fs.realpathSync(root) + path.sep)
  )
    return stop(404);
  let start = 0,
    end = stat.size - 1;
  const range = req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
  if (range) {
    start = Number(range[1]);
    end = Math.min(end, Number(range[2] || end));
    if (start > end) return stop(416);
    res.setHeader(
      "Content-Range",
      "bytes " + start + "-" + end + "/" + stat.size,
    );
  }
  res.writeHead(range ? 206 : 200, {
    "Content-Type": mime[path.extname(f)] || "application/octet-stream",
    "Content-Length": end - start + 1,
    "Accept-Ranges": "bytes",
  });
  if (req.method === "HEAD") return res.end();
  const stream = fs.createReadStream(f, { start, end });
  res.on("close", () => stream.destroy());
  stream.on("error", () => res.destroy());
  stream.pipe(res);
}
http
  .createServer((req, res) => {
    try {
      send(req, res);
    } catch {
      res.writeHead(400).end();
    }
  })
  .listen(port, "127.0.0.1", () =>
    console.log(
      "Speechably · http://" +
        address +
        " · Whisper " +
        (offline ? "local" : "download on first use"),
    ),
  );
