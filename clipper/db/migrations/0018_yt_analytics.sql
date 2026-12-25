-- YouTube Analytics API v2 numbers (Fase 5, point 5): one row per video (latest fetch) + a per-channel fetch log that enforces "at most one fetch per day, never polled".
CREATE TABLE IF NOT EXISTS yt_analytics (
  video_id TEXT PRIMARY KEY,
  channel TEXT,
  views INTEGER,
  avg_view_duration_s REAL,
  avg_view_pct REAL,
  minutes_watched REAL,
  range_start TEXT,
  range_end TEXT,
  fetched_day TEXT,                      -- local date of the fetch (YYYY-MM-DD)
  fetched_at TEXT
);
CREATE TABLE IF NOT EXISTS yt_analytics_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  channel TEXT NOT NULL,
  day TEXT NOT NULL,
  fetched_at TEXT NOT NULL,
  ok INTEGER NOT NULL,
  n_videos INTEGER,
  error TEXT
);
CREATE INDEX IF NOT EXISTS idx_yt_analytics_log_ch_day ON yt_analytics_log(channel, day, ok);
