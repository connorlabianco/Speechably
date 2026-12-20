import { test } from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { readFileSync } from "node:fs";
import { handle, digest } from "./worker.mjs";
const db = new DatabaseSync(":memory:");
db.exec(
  readFileSync(
    new URL("../migrations/0001_studio.sql", import.meta.url),
    "utf8",
  ),
);
const env = {
  DB: {
    prepare(sql) {
      const query = db.prepare(sql);
      return {
        bind(...args) {
          return {
            first: () => query.get(...args),
            all: () => ({ results: query.all(...args) }),
            run: () => ({ meta: query.run(...args) }),
          };
        },
      };
    },
  },
};
const origin = "https://local.example";
async function call(path, who, method = "GET", data, other = {}) {
  return handle(
    new Request(origin + "/api/" + path, {
      method,
      headers: {
        Origin: origin,
        Cookie: "__Host-session=" + who,
        "Content-Type": "application/json",
        "X-Speechably-Action": "delete",
        ...other,
      },
      body: JSON.stringify(data),
    }),
    env,
  );
}
test("guest, missing credentials and fake OAuth state", async () => {
  assert.equal((await call("reviews", "anonymous")).status, 401);
  assert.equal((await call("login", "anonymous")).status, 503);
  Object.assign(env, {
    GOOGLE_CLIENT_ID: "example",
    GOOGLE_CLIENT_SECRET: "test-only",
    APP_ORIGIN: origin,
  });
  const login = await call("login", "anonymous");
  assert.match(login.headers.get("Location"), /code_challenge_method=S256/);
  assert.match(login.headers.get("set-cookie"), /HttpOnly/);
  assert.equal(
    (await call("authorize?state=bad&code=test", "anonymous")).headers.get(
      "Location",
    ),
    "/login?error=oauth",
  );
});
test("scoped review CRUD and deletion cascade", async () => {
  for (const who of ["a", "b"]) {
    db.prepare("INSERT INTO accounts VALUES(?,?)").run(who, who);
    db.prepare("INSERT INTO sessions VALUES(?,?,?)").run(
      await digest(who),
      who,
      Date.now() + 100000,
    );
  }
  const review = {
    name: "Pitch",
    rows: [{ start: 0, end: 2, text: "Hello, world!" }],
    duration: 2,
    audio: "discard",
  };
  assert.equal(
    (
      await call("reviews", "a", "POST", review, {
        Origin: "https://wrong.example",
      })
    ).status,
    403,
  );
  assert.equal((await call("reviews", "a", "POST", {})).status, 400);
  const { id } = await (await call("reviews", "a", "POST", review)).json();
  assert.ok(id);
  assert.equal((await (await call("reviews", "b")).json()).length, 0);
  assert.equal((await call("reviews/" + id, "b")).status, 404);
  assert.equal((await call("reviews/" + id, "b", "DELETE")).status, 404);
  assert.equal(
    (await (await call("reviews/" + id, "a")).json()).audio,
    undefined,
  );
  assert.equal((await call("account", "a", "DELETE")).status, 200);
  assert.equal(db.prepare("SELECT count(*) n FROM reviews").get().n, 0);
  assert.equal((await call("reviews", "a")).status, 401);
  assert.equal((await call("logout", "b", "POST")).status, 200);
  assert.equal((await call("reviews", "b")).status, 401);
});

test("provider callback verifies a signed ID token and sets a revocable session", async (t) => {
  const { generateKeyPair, exportJWK, SignJWT } = await import("jose");
  const { publicKey, privateKey } = await generateKeyPair("RS256");
  const login = await call("login", "visitor");
  const params = new URL(login.headers.get("Location")).searchParams;
  const flow = login.headers.get("set-cookie").split(";")[0];
  const token = await new SignJWT({
    name: "Local user",
    nonce: params.get("nonce"),
  })
    .setProtectedHeader({ alg: "RS256", kid: "local" })
    .setIssuer("https://accounts.google.com")
    .setAudience("example")
    .setSubject("c")
    .setIssuedAt()
    .setExpirationTime("5m")
    .sign(privateKey);
  t.mock.method(globalThis, "fetch", async (url, opts) => {
    if (String(url).includes("/certs"))
      return Response.json({
        keys: [{ ...(await exportJWK(publicKey)), kid: "local", alg: "RS256" }],
      });
    assert.equal(
      await digest(opts.body.get("code_verifier")),
      params.get("code_challenge"),
    );
    return Response.json({ id_token: token });
  });
  env.DB.batch = (stmts) => Promise.all(stmts.map((s) => s.run()));
  const response = await call(
    "authorize?state=" + params.get("state") + "&code=test",
    "visitor",
    "GET",
    undefined,
    { Cookie: flow },
  );
  assert.equal(response.headers.get("Location"), "/history");
  const key = response.headers
    .getSetCookie()
    .find((k) => k.startsWith("__Host-session="))
    .split(";")[0]
    .split("=")[1];
  assert.equal((await (await call("user", key)).json()).name, "Local user");
  assert.equal((await call("account", key, "DELETE")).status, 200);
});
