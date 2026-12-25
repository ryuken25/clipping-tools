-- 0006_music: music swap bookkeeping
-- Idempotent: the runner applies each statement separately and ignores "duplicate column name" / "already exists", so re-running is safe.
-- Rollback (manual, nothing else depends on it): ALTER TABLE clips DROP COLUMN music_action (same for music_reason, music_track_file,
--   music_attribution, music_override, listen_ok, music_report_json) and DROP TABLE music_history.
-- No clip, upload or file is deleted or rewritten by this migration. Old clips keep NULL in every new column, which readers treat as "no music decision" (audio untouched).
-- music_action: keep | replace | strip | reject (the decision actually applied). music_override: NULL = auto, else keep | replace | strip (dashboard toggle, wins over auto).
-- listen_ok: 0 = not listened yet, 1 = the user pressed "Sudah didengar" (needed before auto upload when the QA flag flag_for_listen is set).
ALTER TABLE clips ADD COLUMN music_action TEXT;
ALTER TABLE clips ADD COLUMN music_reason TEXT;
ALTER TABLE clips ADD COLUMN music_track_file TEXT;
ALTER TABLE clips ADD COLUMN music_attribution TEXT;
ALTER TABLE clips ADD COLUMN music_override TEXT;
ALTER TABLE clips ADD COLUMN listen_ok INTEGER DEFAULT 0;
ALTER TABLE clips ADD COLUMN music_report_json TEXT;
CREATE TABLE IF NOT EXISTS music_history(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id INTEGER,
  track_file TEXT NOT NULL,
  mood TEXT,
  used_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_music_history_used ON music_history(used_at);
CREATE INDEX IF NOT EXISTS ix_music_history_clip ON music_history(clip_id);
CREATE INDEX IF NOT EXISTS ix_clips_music_action ON clips(music_action);
