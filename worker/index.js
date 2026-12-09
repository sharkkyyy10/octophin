// Edge entry point for Octophin.
//   /healthz, /api/health          health checks
//   GET  /api/status               {born:false} before the first release, else {born:true,status}
//   POST /api/update               a visitor's browser drops one trained arm update (opt-in)
//   GET  /api/updates, POST /api/ack   the day/night cycles collect and acknowledge updates
//                                  (Bearer RELAY_TOKEN, a Worker secret)
//   GET  /live/<file>              the newest generation, read from the latest GitHub Release
//   everything else                the static site (single-page fallback for HTML routes)
// The relay does no training. D1 keeps the queue; updates expire after three days.
const REPO = "sharkkyyy10/octophin";
const LIVE_FILES = new Map([
  ["creature.bin", "application/octet-stream"],
  ["lineage.json", "application/json"],
  ["lesson.txt", "text/plain; charset=utf-8"],
  ["status.json", "application/json"],
]);
const LIVE_TTL_MS = 60_000;
const MAX_BODY = 120_000;
const MAX_Q_CHARS = 64_000;
const PER_IP_PER_HOUR = 10;
const MAX_QUEUE = 2_000;
const KEEP_S = 3 * 24 * 3600;
const BATCH = 200;
const B64 = /^[A-Za-z0-9+/]+={0,2}$/;
const WHO = /^[0-9a-f]{32}$/;
const TEXT = /^[\n\x20-\x7E]+$/;
const TEACHER = /^[a-z0-9][a-z0-9:._/-]{0,47}$/i;

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
const bad = (msg, status = 400) => json({ error: msg }, status);

async function sha256hex(text) {
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function authorised(request, env) {
  if (!env.RELAY_TOKEN || env.RELAY_TOKEN.length < 32) return null;
  const given = await sha256hex(request.headers.get("authorization") || "");
  return given === (await sha256hex(`Bearer ${env.RELAY_TOKEN}`));
}

function validUpdate(u) {
  return (
    u !== null &&
    typeof u === "object" &&
    Number.isSafeInteger(u.gen) && u.gen >= 0 &&
    Number.isInteger(u.arm) && u.arm >= 0 && u.arm < 64 &&
    (u.hemisphere === "L" || u.hemisphere === "R") &&
    typeof u.scale === "number" && Number.isFinite(u.scale) && u.scale > 0 && u.scale < 1 &&
    typeof u.q === "string" && u.q.length > 0 && u.q.length <= MAX_Q_CHARS && B64.test(u.q) &&
    // optional: anonymous contributor key, and the seed, step count and night count that let
    // CI re-run the update to check it
    (u.who === undefined || (typeof u.who === "string" && WHO.test(u.who))) &&
    (u.seed === undefined || (Number.isSafeInteger(u.seed) && u.seed >= 0 && u.seed < 2 ** 32)) &&
    (u.steps === undefined || (Number.isSafeInteger(u.steps) && u.steps >= 1 && u.steps <= 1_000_000)) &&
    (u.sleeps === undefined || (Number.isSafeInteger(u.sleeps) && u.sleeps >= 0)) &&
    // optional teacher lesson: the text the arm trained on (CI re-trains from it) and a label
    (u.text === undefined || (typeof u.text === "string" && u.text.length >= 200 && u.text.length <= 20_000 && TEXT.test(u.text) &&
      Number.isSafeInteger(u.seed) && Number.isSafeInteger(u.steps) && typeof u.who === "string")) &&
    (u.teacher === undefined || (typeof u.teacher === "string" && TEACHER.test(u.teacher)))
  );
}

async function api(request, env, url) {
  // Born or not, always answered with 200, so the page can check without a failed request.
  if (url.pathname === "/api/status" && request.method === "GET") {
    const res = await live("status.json");
    if (res.status === 404) return json({ born: false });
    if (!res.ok) return res;
    try {
      return json({ born: true, status: JSON.parse(await res.text()) });
    } catch {
      return bad("release status is not JSON", 502);
    }
  }
  const db = env.DB;
  if (url.pathname === "/api/health" && request.method === "GET") {
    const row = await db.prepare("SELECT 1 AS ok").first();
    return json({ db: row && row.ok === 1 ? "ok" : "down" });
  }

  if (url.pathname === "/api/update" && request.method === "POST") {
    if (Number(request.headers.get("content-length") || 0) > MAX_BODY) return bad("too big", 413);
    const text = await request.text();
    if (text.length > MAX_BODY) return bad("too big", 413);
    let u;
    try {
      u = JSON.parse(text);
    } catch {
      return bad("invalid JSON");
    }
    if (!validUpdate(u)) return bad("not a valid arm update");
    const nowS = Math.floor(Date.now() / 1000);
    const hour = Math.floor(nowS / 3600);
    const ipHash = await sha256hex(`${request.headers.get("cf-connecting-ip") || "0.0.0.0"}|${hour}|octophin`);
    await db.batch([
      db.prepare("DELETE FROM ip_hits WHERE hour < ?1").bind(hour),
      db.prepare("DELETE FROM updates WHERE created_at < ?1").bind(nowS - KEEP_S),
    ]);
    const hits = await db.prepare("SELECT n FROM ip_hits WHERE ip_hash = ?1 AND hour = ?2").bind(ipHash, hour).first();
    if (hits && hits.n >= PER_IP_PER_HOUR) return bad("slow down, little arm", 429);
    const queued = await db.prepare("SELECT COUNT(*) AS n FROM updates").first();
    if (queued && queued.n >= MAX_QUEUE) return bad("the creature is full; try after the next cycle", 503);
    const body = JSON.stringify({ gen: u.gen, hemisphere: u.hemisphere, arm: u.arm, scale: u.scale, q: u.q, who: u.who, seed: u.seed, steps: u.steps, sleeps: u.sleeps, text: u.text, teacher: u.teacher });
    await db.batch([
      db.prepare("INSERT INTO updates (created_at, gen, arm, body) VALUES (?1, ?2, ?3, ?4)").bind(nowS, u.gen, u.arm, body),
      db
        .prepare("INSERT INTO ip_hits (ip_hash, hour, n) VALUES (?1, ?2, 1) ON CONFLICT(ip_hash, hour) DO UPDATE SET n = n + 1")
        .bind(ipHash, hour),
    ]);
    return json({ ok: true }, 202);
  }

  if ((url.pathname === "/api/updates" && request.method === "GET") || (url.pathname === "/api/ack" && request.method === "POST")) {
    const ok = await authorised(request, env);
    if (ok === null) return bad("relay token not configured", 503);
    if (!ok) return bad("unauthorized", 401);
    if (request.method === "GET") {
      const { results } = await db.prepare("SELECT id, body FROM updates ORDER BY id LIMIT ?1").bind(BATCH).all();
      return json(results.map((r) => ({ key: String(r.id), body: r.body })));
    }
    let keys;
    try {
      ({ keys } = JSON.parse(await request.text()));
    } catch {
      return bad("invalid JSON");
    }
    // Keys are the decimal ids /api/updates handed out; anything else is ignored.
    const ids = (Array.isArray(keys) ? keys : [])
      .filter((k) => (typeof k === "string" && /^[1-9][0-9]{0,14}$/.test(k)) || (Number.isSafeInteger(k) && k > 0))
      .map((k) => Number(k))
      .slice(0, 1000);
    let deleted = 0;
    for (let i = 0; i < ids.length; i += 90) {
      const chunk = ids.slice(i, i + 90);
      const r = await db.prepare(`DELETE FROM updates WHERE id IN (${chunk.map((_, j) => `?${j + 1}`).join(",")})`).bind(...chunk).run();
      deleted += Number(r?.meta?.changes ?? 0);
    }
    return json({ deleted });
  }
  return bad("not found", 404);
}

const liveCache = new Map();

async function live(name) {
  const type = LIVE_FILES.get(name);
  if (!type) return bad("not found", 404);
  const hit = liveCache.get(name);
  let body;
  if (hit && Date.now() - hit.at < LIVE_TTL_MS) body = hit.body;
  else {
    let res;
    try {
      res = await fetch(`https://github.com/${REPO}/releases/latest/download/${name}`, { redirect: "follow" });
    } catch {
      return bad("release storage unreachable", 502);
    }
    if (res.status === 404) return bad("not born yet", 404);
    if (!res.ok) return bad(`release storage answered ${res.status}`, 502);
    body = await res.arrayBuffer();
    liveCache.set(name, { at: Date.now(), body });
  }
  return new Response(body, { headers: { "content-type": type, "cache-control": "public, max-age=60" } });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/healthz") {
      return new Response("ok", { headers: { "content-type": "text/plain", "cache-control": "no-store" } });
    }
    if (url.pathname.startsWith("/api/")) {
      try {
        return await api(request, env, url);
      } catch {
        return bad("internal error", 500);
      }
    }
    if (url.pathname.startsWith("/live/") && request.method === "GET") return live(url.pathname.slice(6));
    const res = await env.ASSETS.fetch(request);
    if (res.status === 404 && (request.headers.get("accept") || "").includes("text/html")) {
      return env.ASSETS.fetch(new Request(new URL("/index.html", url), request));
    }
    return res;
  },
};
