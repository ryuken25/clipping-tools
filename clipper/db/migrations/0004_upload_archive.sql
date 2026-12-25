-- 0004_upload_archive: replaced upload rows when a new edit version of an uploaded clip is uploaded (Edit Video, FASE 8). Idempotent.
-- Rollback (manual, nothing else depends on it): DROP TABLE upload_archive;
CREATE TABLE IF NOT EXISTS upload_archive(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id INTEGER NOT NULL,
  channel TEXT,
  video_id TEXT NOT NULL,
  studio_url TEXT,
  watch_url TEXT,
  privacy TEXT,
  uploaded_at TEXT,
  hidden_at TEXT,
  file_sha256 TEXT,
  edit_version INTEGER,
  archived_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_upload_archive_clip ON upload_archive(clip_id);
CREATE INDEX IF NOT EXISTS ix_upload_archive_sha ON upload_archive(file_sha256);
