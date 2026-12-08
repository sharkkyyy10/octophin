-- The relay queue for arm updates that visitors' browsers trained, plus per-IP-hash rate
-- limits. Rows hold only the update itself and a salted hash of the sender's address.
CREATE TABLE IF NOT EXISTS updates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at INTEGER NOT NULL,
  gen INTEGER NOT NULL,
  arm INTEGER NOT NULL,
  body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS updates_created ON updates (created_at);
CREATE TABLE IF NOT EXISTS ip_hits (
  ip_hash TEXT NOT NULL,
  hour INTEGER NOT NULL,
  n INTEGER NOT NULL,
  PRIMARY KEY (ip_hash, hour)
);
