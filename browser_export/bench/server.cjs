// Static server for browser benchmarks: the app's worker files from frontend/public (run
// `node prepare.cjs` there first), the bench page, a model pack, Whisper and test audio.
// ISOLATE=1 adds COOP/COEP, as the deployed site does, so WebAssembly threads are available.
//   ISOLATE=1 PORT=8798 node server.cjs <frontend/public> <pack dir> <whisper dir> <audio dir>
const fs = require("node:fs"), http = require("node:http"), path = require("node:path");
const [site, pack, whisper, audio] = process.argv.slice(2).map((p) => path.resolve(p));
const page = path.join(__dirname, "page.html");
const mime = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".wasm": "application/wasm", ".wav": "audio/wav" };
http.createServer((req, res) => {
  const p = new URL(req.url, "http://x").pathname;
  if (process.env.ISOLATE === "1") {
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  }
  res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  if (p === "/api/auth-config") { res.writeHead(200, { "Content-Type": "application/json" }); return res.end('{"offline":true}'); }
  let root = site, rel = p.slice(1);
  if (p === "/" || p === "/bench.html") { root = __dirname; rel = "page.html"; }
  else if (p.startsWith("/models/whisper/")) { root = whisper; rel = p.slice(16); }
  else if (p.startsWith("/models/")) { root = pack; rel = p.slice(8); }
  else if (p.startsWith("/audio/")) { root = audio; rel = p.slice(7); }
  const f = root === __dirname ? page : path.join(root, rel);
  if (!f.startsWith(root) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) {
    if (p === "/models/voice.json" || p === "/models/text.json") { res.writeHead(200, { "Content-Type": "application/json" }); return res.end("null"); }
    res.writeHead(404); return res.end();
  }
  res.writeHead(200, { "Content-Type": mime[path.extname(f)] || "application/octet-stream", "Content-Length": fs.statSync(f).size });
  fs.createReadStream(f).pipe(res);
}).listen(Number(process.env.PORT || 8798), "127.0.0.1");
