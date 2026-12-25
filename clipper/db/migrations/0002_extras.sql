-- 0002_extras: columns/tables the dashboard needs on top of the spec schema.
-- The runner applies each statement separately and ignores "duplicate column name", so re-running is safe.
ALTER TABLE jobs ADD COLUMN progress INTEGER DEFAULT 0;
ALTER TABLE jobs ADD COLUMN result_json TEXT;
ALTER TABLE jobs ADD COLUMN error TEXT;
ALTER TABLE jobs ADD COLUMN error_code TEXT;
ALTER TABLE quota_log ADD COLUMN label TEXT;
ALTER TABLE clips ADD COLUMN source_start_s REAL;
ALTER TABLE clips ADD COLUMN source_end_s REAL;
ALTER TABLE clips ADD COLUMN file_mtime REAL;
ALTER TABLE clips ADD COLUMN file_size INTEGER;
ALTER TABLE uploads ADD COLUMN file_sha256 TEXT;
CREATE TABLE IF NOT EXISTS settings(
  key TEXT PRIMARY KEY,
  value_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_uploads_sha ON uploads(file_sha256);
