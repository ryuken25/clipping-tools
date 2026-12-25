-- 0011_post_snaps: one row per post per sync, so growth over the last 60 minutes / hours can be computed for TikTok, Instagram and Facebook
-- (YouTube already keeps yt_stats). Additive. Rollback: DROP TABLE post_snaps.
CREATE TABLE IF NOT EXISTS post_snaps(
  platform TEXT NOT NULL,
  post_id TEXT NOT NULL,
  fetched_at TEXT NOT NULL,
  views INTEGER,
  likes INTEGER,
  comments INTEGER,
  shares INTEGER,
  saves INTEGER,
  reach INTEGER
);
CREATE INDEX IF NOT EXISTS ix_post_snaps ON post_snaps(platform, post_id, fetched_at);
