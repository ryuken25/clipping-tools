-- 0003_clip_edits: Edit Video (multi-speaker). Idempotent: IF NOT EXISTS + the runner ignores "duplicate column name".
-- Rollback (manual, nothing else depends on these): DROP TABLE clip_edits; DROP TABLE talents; ALTER TABLE uploads DROP COLUMN edit_version; ALTER TABLE uploads DROP COLUMN hid_old_at;
CREATE TABLE IF NOT EXISTS clip_edits(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
  version INTEGER NOT NULL,
  parent_version INTEGER,
  edits_json TEXT NOT NULL DEFAULT '{}',
  note TEXT,
  created_at TEXT,
  rendered_path TEXT,
  qa_json TEXT,
  is_active INTEGER NOT NULL DEFAULT 0,
  file_sha256 TEXT,
  UNIQUE(clip_id, version)
);
CREATE INDEX IF NOT EXISTS ix_clip_edits_clip ON clip_edits(clip_id, version);
CREATE TABLE IF NOT EXISTS talents(
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  channel TEXT,
  color TEXT,
  created_at TEXT
);
ALTER TABLE uploads ADD COLUMN edit_version INTEGER;
ALTER TABLE uploads ADD COLUMN hid_old_at TEXT;
