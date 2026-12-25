-- 0014_blind_tests: P5 blind test (external director vs LLM director). Additive. Rollback: DROP TABLE blind_reveal, blind_ratings, blind_items, blind_tests. Numbered 0014 on purpose, db.migrate applies by file name so the gap before 0015 is safe.
CREATE TABLE IF NOT EXISTS blind_tests(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  source_id TEXT,
  plan_id INTEGER,
  status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('draft','open','revealed','archived')),
  seed TEXT NOT NULL,
  fingerprint_json TEXT,
  created_at TEXT,
  revealed_at TEXT,
  meta_json TEXT
);
CREATE TABLE IF NOT EXISTS blind_items(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  test_id INTEGER NOT NULL REFERENCES blind_tests(id) ON DELETE CASCADE,
  moment_key TEXT NOT NULL,
  moment_order INTEGER NOT NULL,
  source_start REAL,
  source_end REAL,
  label TEXT NOT NULL CHECK(label IN ('A','B')),
  origin TEXT NOT NULL CHECK(origin IN ('external','llm')),
  token TEXT NOT NULL UNIQUE,
  video_path TEXT NOT NULL,
  clip_id INTEGER,
  plan_path TEXT,
  plan_sha256 TEXT NOT NULL,
  plan_hashed_at TEXT,
  qa_json TEXT,
  director_json TEXT,
  created_at TEXT,
  UNIQUE(test_id, moment_key, label),
  UNIQUE(test_id, moment_key, origin)
);
CREATE INDEX IF NOT EXISTS ix_blind_items_test ON blind_items(test_id, moment_order, label);
CREATE TABLE IF NOT EXISTS blind_ratings(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  item_id INTEGER NOT NULL REFERENCES blind_items(id) ON DELETE CASCADE,
  rater TEXT NOT NULL DEFAULT 'owner',
  hook INTEGER CHECK(hook BETWEEN 1 AND 5),
  rhythm INTEGER CHECK(rhythm BETWEEN 1 AND 5),
  sfx INTEGER CHECK(sfx BETWEEN 1 AND 5),
  vfx INTEGER CHECK(vfx BETWEEN 1 AND 5),
  overall INTEGER CHECK(overall BETWEEN 1 AND 5),
  comment TEXT,
  watched_s REAL NOT NULL DEFAULT 0,
  head_watched INTEGER NOT NULL DEFAULT 0,
  created_at TEXT,
  updated_at TEXT,
  UNIQUE(item_id, rater)
);
CREATE TABLE IF NOT EXISTS blind_reveal(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  test_id INTEGER NOT NULL REFERENCES blind_tests(id) ON DELETE CASCADE,
  moment_key TEXT NOT NULL,
  rater TEXT NOT NULL DEFAULT 'owner',
  pick TEXT CHECK(pick IN ('A','B','sama') OR pick IS NULL),
  submitted_at TEXT NOT NULL,
  examples_written INTEGER NOT NULL DEFAULT 0,
  UNIQUE(test_id, moment_key, rater)
)
