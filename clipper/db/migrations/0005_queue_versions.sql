-- 0005_queue_versions: single GPU queue (P3.1) + clip version grouping (P3.2). Idempotent: the runner ignores "duplicate column name".
-- Rollback (manual, nothing else depends on it): ALTER TABLE jobs DROP COLUMN pid; (same for gpu, owner_pid, run_started_at, cancel_requested);
--   ALTER TABLE clips DROP COLUMN superseded_by; ALTER TABLE clips DROP COLUMN version_group; DROP INDEX ix_clips_group; DROP INDEX ix_jobs_gpu_status.
-- No clip, upload or file is ever deleted by this migration: superseded_by only HIDES older versions from the default grid.
ALTER TABLE jobs ADD COLUMN pid INTEGER;
ALTER TABLE jobs ADD COLUMN gpu INTEGER DEFAULT 0;
ALTER TABLE jobs ADD COLUMN owner_pid INTEGER;
ALTER TABLE jobs ADD COLUMN run_started_at TEXT;
ALTER TABLE jobs ADD COLUMN cancel_requested INTEGER DEFAULT 0;
CREATE INDEX IF NOT EXISTS ix_jobs_gpu_status ON jobs(gpu, status);
ALTER TABLE clips ADD COLUMN superseded_by INTEGER;
ALTER TABLE clips ADD COLUMN version_group INTEGER;
CREATE INDEX IF NOT EXISTS ix_clips_group ON clips(version_group);
