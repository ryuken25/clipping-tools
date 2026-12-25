-- 0001_init: Clipping Tools single source of truth (idempotent: IF NOT EXISTS everywhere)
CREATE TABLE IF NOT EXISTS projects(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_url TEXT NOT NULL DEFAULT '',
  source_title TEXT,
  source_channel TEXT,
  template TEXT,
  created_at TEXT,
  notes TEXT
);

CREATE TABLE IF NOT EXISTS clips(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
  slug TEXT NOT NULL,
  file_path TEXT NOT NULL,
  file_sha256 TEXT NOT NULL UNIQUE,
  duration_s REAL,
  qa_score REAL,
  qa_flags_json TEXT,
  template TEXT,
  channel TEXT NOT NULL DEFAULT 'momen' CHECK(channel IN ('vtuber','momen','kas')),
  title_en TEXT,
  title_id TEXT,
  title_final TEXT,
  description TEXT,
  user_hashtags_json TEXT,
  context_line TEXT,
  created_at TEXT,
  updated_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_clips_file_path ON clips(file_path);
CREATE INDEX IF NOT EXISTS ix_clips_project ON clips(project_id);
CREATE INDEX IF NOT EXISTS ix_clips_created ON clips(created_at);

CREATE TABLE IF NOT EXISTS uploads(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id INTEGER NOT NULL UNIQUE REFERENCES clips(id) ON DELETE CASCADE,
  channel TEXT NOT NULL CHECK(channel IN ('vtuber','momen','kas')),
  video_id TEXT NOT NULL UNIQUE,
  studio_url TEXT,
  watch_url TEXT,
  privacy TEXT NOT NULL DEFAULT 'private' CHECK(privacy IN ('private','unlisted','public')),
  publish_at TEXT,
  uploaded_at TEXT,
  published_at TEXT,
  hidden_at TEXT,
  upload_status TEXT,
  rejection_reason TEXT,
  licensed_content INTEGER,
  last_checked_at TEXT
);

CREATE TABLE IF NOT EXISTS yt_stats(
  video_id TEXT NOT NULL,
  views INTEGER,
  likes INTEGER,
  comments INTEGER,
  fetched_at TEXT NOT NULL,
  source TEXT NOT NULL CHECK(source IN ('scrape','api'))
);
CREATE INDEX IF NOT EXISTS ix_yt_stats_video ON yt_stats(video_id, fetched_at);

CREATE TABLE IF NOT EXISTS channel_stats(
  channel TEXT NOT NULL,
  subscribers INTEGER,
  total_views INTEGER,
  video_count INTEGER,
  fetched_at TEXT NOT NULL,
  source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_channel_stats ON channel_stats(channel, fetched_at);

CREATE TABLE IF NOT EXISTS quota_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  day_pt TEXT NOT NULL,
  op TEXT NOT NULL,
  units INTEGER NOT NULL,
  video_id TEXT,
  ok INTEGER NOT NULL,
  error TEXT,
  at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_quota_day ON quota_log(day_pt);

CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  args_json TEXT,
  status TEXT NOT NULL,
  log_path TEXT,
  started_at TEXT,
  finished_at TEXT
);
