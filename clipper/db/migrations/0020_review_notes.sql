-- Review Notes table for feedback loops & corrections (Fase 9, Point D)
CREATE TABLE IF NOT EXISTS review_notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id TEXT NOT NULL,
  timestamp REAL,                                              -- timestamp in clip / source (seconds)
  issue TEXT NOT NULL,                                         -- user feedback text
  category TEXT NOT NULL CHECK(category IN ('framing', 'split', 'audio', 'timing', 'pacing', 'general')),
  action_taken TEXT,                                           -- engineering fix / regression test created
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_review_notes_clip ON review_notes(clip_id);
CREATE INDEX IF NOT EXISTS idx_review_notes_cat ON review_notes(category);
