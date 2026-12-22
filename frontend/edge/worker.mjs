import { createRemoteJWKSet, jwtVerify, base64url } from "jose";
import { route, features, expire } from "./study.mjs";
const jwks = createRemoteJWKSet(
  new URL("https://www.googleapis.com/oauth2/v3/certs"),
);
const random = () =>
  base64url.encode(crypto.getRandomValues(new Uint8Array(32)));
export const digest = async (value) =>
  base64url.encode(
    new Uint8Array(
      await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value)),
    ),
  );
const cookie = (key, value, ttl) =>
  "__Host-" +
  key +
  "=" +
  value +
  "; Max-Age=" +
  ttl +
  "; Path=/; HttpOnly; SameSite=Lax; Secure";
const read = (req, key) =>
  req.headers
    .get("Cookie")
    ?.split(/;\s*/)
    .find((s) => s.startsWith("__Host-" + key + "="))
    ?.split("=")[1];
const headers = {
  "Cache-Control": "no-store",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
};
const json = (v, status = 200) => Response.json(v, { status, headers });
const error = (message, status = 400) => json({ error: message }, status);
function redirect(target, ...cookies) {
  const h = new Headers({ ...headers, Location: target });
  for (const value of cookies) h.append("Set-Cookie", value);
  return new Response(null, { status: 302, headers: h });
}
async function google(req, env, url) {
  const callback = env.APP_ORIGIN + "/api/authorize";
  if (url.pathname === "/api/login") {
    const state = random(),
      nonce = random(),
      verifier = random();
    const params = new URLSearchParams({
      client_id: env.GOOGLE_CLIENT_ID,
      redirect_uri: callback,
      response_type: "code",
      scope: "openid profile",
      state,
      nonce,
      code_challenge: await digest(verifier),
      code_challenge_method: "S256",
    });
    return redirect(
      "https://accounts.google.com/o/oauth2/v2/auth?" + params,
      cookie("flow", [state, nonce, verifier].join("."), 600),
    );
  }
  const [state, nonce, verifier] = (read(req, "flow") || "").split(".");
  const code = url.searchParams.get("code"),
    clear = cookie("flow", "", 0);
  try {
    if (
      !state ||
      !nonce ||
      !verifier ||
      state !== url.searchParams.get("state") ||
      !code
    )
      throw Error();
    const res = await fetch("https://oauth2.googleapis.com/token", {
      method: "POST",
      body: new URLSearchParams({
        code,
        client_id: env.GOOGLE_CLIENT_ID,
        client_secret: env.GOOGLE_CLIENT_SECRET,
        redirect_uri: callback,
        grant_type: "authorization_code",
        code_verifier: verifier,
      }),
    });
    if (!res.ok) throw Error();
    const { payload } = await jwtVerify((await res.json()).id_token, jwks, {
      issuer: ["https://accounts.google.com", "accounts.google.com"],
      audience: env.GOOGLE_CLIENT_ID,
      algorithms: ["RS256"],
      requiredClaims: ["sub", "exp", "iat", "nonce"],
    });
    if (
      !payload.sub ||
      nonce !== payload.nonce ||
      (payload.azp && payload.azp !== env.GOOGLE_CLIENT_ID)
    )
      throw Error();
    const session = random(),
      ttl = 604800,
      now = Date.now();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM sessions WHERE expires<=? OR digest=?").bind(
        now,
        await digest(read(req, "session") || ""),
      ),
      env.DB.prepare(
        "INSERT INTO accounts(id,name) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name",
      ).bind(payload.sub, payload.name || "Speaker"),
      env.DB.prepare("INSERT INTO sessions VALUES(?,?,?)").bind(
        await digest(session),
        payload.sub,
        now + ttl * 1000,
      ),
    ]);
    return redirect("/history", clear, cookie("session", session, ttl));
  } catch {
    return redirect("/login?error=oauth", clear);
  }
}
function validReview(r) {
  return (
    typeof r?.name === "string" &&
    r.name.length <= 300 &&
    Number.isFinite(r.duration) &&
    r.duration > 0 &&
    r.duration <= 901 &&
    Array.isArray(r.rows) &&
    r.rows.length > 0 &&
    r.rows.length <= 2500 &&
    r.rows.every(
      (x) =>
        typeof x?.text === "string" &&
        x.text.length <= 5000 &&
        Number.isFinite(x.start) &&
        Number.isFinite(x.end) &&
        x.start >= 0 &&
        x.end > x.start &&
        x.end <= r.duration + 0.5,
    )
  );
}
function clean(r) {
  const rows = r.rows.map((x) => {
    const row = { start: x.start, end: x.end, text: x.text };
    for (const key of [
      "status",
      "words",
      "voice",
      "voice_raw",
      "prosody",
      "conflict",
      "residual_z",
      "voice_reliability",
      "p_incongruent",
      "tone",
      "word_tone",
      "outcome",
      "strength",
      "mismatch_score",
      "rank",
    ]) {
      if (["status", "outcome", "strength"].includes(key)) {
        if (typeof x[key] === "string") row[key] = x[key].slice(0, 30);
        continue;
      }
      if (key === "conflict") {
        if (typeof x.conflict?.message === "string")
          row.conflict = { message: x.conflict.message.slice(0, 1000) };
        continue;
      }
      if (typeof x[key] === "number") row[key] = x[key];
      else if (x[key] && typeof x[key] === "object")
        row[key] = Object.fromEntries(
          Object.entries(x[key]).filter(
            ([k, v]) => typeof v === "number" && k.length < 30,
          ),
        );
    }
    return row;
  });
  return {
    name: r.name,
    rows,
    duration: r.duration,
    date: new Date().toISOString(),
    engine: "Cloud copy",
  };
}
export async function handle(req, env) {
  const url = new URL(req.url),
    path = url.pathname.slice(4),
    method = req.method;
  if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(req);
  if (method !== "GET" && req.headers.get("Origin") !== url.origin)
    return error("Origin required", 403);
  const enabled = Boolean(
    env.DB &&
    env.GOOGLE_CLIENT_ID &&
    env.GOOGLE_CLIENT_SECRET &&
    env.APP_ORIGIN === url.origin,
  );
  if (path === "/auth-config")
    return json({
      mode: enabled ? "both" : "guest",
      edge: true,
      google_enabled: enabled,
      ...features(env),
    });
  if (path === "/share" || path === "/study" || path.startsWith("/study/"))
    return route(req, env, path, { json, error });
  if (method === "GET" && ["/login", "/authorize"].includes(path))
    return enabled
      ? google(req, env, url)
      : error("Sign-in not configured", 503);
  const session = read(req, "session");
  if (!session)
    return path === "/user"
      ? json(null)
      : error("Sign in to use cloud history.", 401);
  const key = await digest(session);
  const user = await env.DB.prepare(
    "SELECT a.id,a.name FROM accounts a JOIN sessions s ON a.id=s.owner WHERE s.digest=? AND s.expires>?",
  )
    .bind(key, Date.now())
    .first();
  if (!user)
    return path === "/user" ? json(null) : error("Session expired", 401);
  if (path === "/user" && method === "GET")
    return json({ name: user.name, auth_provider: "google" });
  if (
    method === "DELETE" &&
    req.headers.get("X-Speechably-Action") !== "delete"
  )
    return error("Deletion not confirmed", 403);
  if (
    (path === "/logout" && method === "POST") ||
    (path === "/account" && method === "DELETE")
  ) {
    await (
      path === "/logout"
        ? env.DB.prepare("DELETE FROM sessions WHERE digest=?").bind(key)
        : env.DB.prepare("DELETE FROM accounts WHERE id=?").bind(user.id)
    ).run();
    return Response.json(
      { ok: true },
      { headers: { ...headers, "Set-Cookie": cookie("session", "", 0) } },
    );
  }
  if (path === "/reviews" && method === "GET") {
    const { results } = await env.DB.prepare(
      "SELECT id, created AS date, json_extract(data,'$.name') AS name, json_extract(data,'$.duration') AS duration, json_extract(data,'$.avg_wps') AS avg_wps FROM reviews WHERE owner=? ORDER BY created DESC LIMIT 100",
    )
      .bind(user.id)
      .all();
    return json(results);
  }
  if (path === "/reviews" && method === "POST") {
    if (!req.headers.get("content-type")?.startsWith("application/json"))
      return error("JSON required", 415);
    if (Number(req.headers.get("content-length")) > 1000000)
      return error("Review exceeds 1 MB", 413);
    const body = await req.text();
    if (new TextEncoder().encode(body).length > 1000000)
      return error("Review exceeds 1 MB", 413);
    let review;
    try {
      review = JSON.parse(body);
    } catch {
      return error("Invalid JSON");
    }
    if (!validReview(review)) return error("Invalid review");
    const record = clean(review),
      id = crypto.randomUUID();
    record.avg_wps =
      record.rows.reduce((s, x) => s + x.text.trim().split(/\s+/).length, 0) /
      record.duration;
    const result = await env.DB.prepare(
      "INSERT INTO reviews(id,owner,created,data) SELECT ?,?,?,? WHERE (SELECT count(*) FROM reviews WHERE owner=?)<100",
    )
      .bind(id, user.id, record.date, JSON.stringify(record), user.id)
      .run();
    return result.meta.changes
      ? json({ id }, 201)
      : error("Library full. Delete a cloud review before saving.", 409);
  }
  const id = path.match(/^\/reviews\/([a-f0-9-]{36})$/)?.[1];
  if (id && method === "GET") {
    const item = await env.DB.prepare(
      "SELECT data FROM reviews WHERE id=? AND owner=?",
    )
      .bind(id, user.id)
      .first();
    if (item) return json(JSON.parse(item.data));
  }
  if (id && method === "DELETE") {
    const result = await env.DB.prepare(
      "DELETE FROM reviews WHERE id=? AND owner=?",
    )
      .bind(id, user.id)
      .run();
    if (result.meta.changes) return json({ ok: true });
  }
  return error("Not found", 404);
}
export default {
  async fetch(req, env) {
    try {
      return await handle(req, env);
    } catch {
      return error("Service unavailable. Try again.", 503);
    }
  },
  async scheduled(event, env) {
    await expire(env);
  },
};
