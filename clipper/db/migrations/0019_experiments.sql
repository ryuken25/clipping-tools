-- Experiments table for controlled A/B testing (Fase 8, Point F)
-- Testing Format (A_cold_open_light vs B_cold_open_full vs C_own_voice_hook) vs Topic (emotion/debate score)
CREATE TABLE IF NOT EXISTS experiments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id TEXT NOT NULL,
  platform TEXT NOT NULL DEFAULT 'youtube', -- 'youtube' | 'tiktok'
  variant TEXT NOT NULL,                    -- 'A_cold_open_light' | 'B_cold_open_full' | 'C_own_voice_hook'
  topic_tag TEXT,                           -- e.g. 'podcast', 'religi', 'seleb', 'curhat'
  emotion_score REAL,                       -- 0.0-10.0 topic score from moment_picker
  upload_time TEXT,                         -- ISO datetime of upload
  views_1h INTEGER,
  views_24h INTEGER,
  views_72h INTEGER,
  apv REAL,                                 -- average percentage viewed (0.0-100.0)
  likes INTEGER,
  shares INTEGER,
  comments INTEGER,
  stats_updated_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_experiments_clip ON experiments(clip_id, platform);
CREATE INDEX IF NOT EXISTS idx_experiments_variant ON experiments(variant);
CREATE INDEX IF NOT EXISTS idx_experiments_upload ON experiments(upload_time);
