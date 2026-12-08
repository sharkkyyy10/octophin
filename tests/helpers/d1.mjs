// A D1 binding over node:sqlite, for tests and the local relay. Mirrors the parts of the
// D1 API the worker uses: prepare().bind().first()/all()/run() and batch().
import fs from 'node:fs';
import { DatabaseSync } from 'node:sqlite';

export function createD1(schemaFile, file = ':memory:') {
  const db = new DatabaseSync(file);
  for (const stmt of fs.readFileSync(schemaFile, 'utf8').split(';').map((s) => s.trim()).filter((s) => s && !/^--[^\n]*$/.test(s))) db.exec(stmt);
  const mk = (sql, params = []) => ({
    sql, params,
    bind: (...p) => mk(sql, p),
    first: async () => db.prepare(sql).get(...params) ?? null,
    all: async () => ({ results: db.prepare(sql).all(...params), success: true, meta: {} }),
    run: async () => { const r = db.prepare(sql).run(...params); return { success: true, meta: { changes: Number(r.changes) } }; },
  });
  return {
    prepare: (sql) => mk(sql),
    batch: async (stmts) => {
      db.exec('BEGIN');
      try { const out = stmts.map((s) => ({ results: db.prepare(s.sql).all(...s.params), success: true })); db.exec('COMMIT'); return out; }
      catch (e) { db.exec('ROLLBACK'); throw e; }
    },
  };
}
