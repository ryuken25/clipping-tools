-- 0015_sfx_prefs: listening page thumbs up or down, favourites and a manual retire per SFX id (catalogue key or usr:id). Additive. Rollback: DROP TABLE sfx_prefs (nothing else reads it).
CREATE TABLE IF NOT EXISTS sfx_prefs (
  sfx_id TEXT PRIMARY KEY,
  rating INTEGER NOT NULL DEFAULT 0 CHECK (rating IN (-1, 0, 1)),
  favorite INTEGER NOT NULL DEFAULT 0 CHECK (favorite IN (0, 1)),
  retired INTEGER CHECK (retired IS NULL OR retired IN (0, 1)),
  retired_reason TEXT,
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_sfx_prefs_updated ON sfx_prefs(updated_at)
