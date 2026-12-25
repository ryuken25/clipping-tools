-- Production Sheet v2 (spec, Fase 3): one row per sheet-driven clip + retention numbers the YouTube/TikTok APIs in this repo do not store.
CREATE TABLE IF NOT EXISTS prod_sheets (
  clip_id TEXT PRIMARY KEY,
  batch_id TEXT,
  source_id TEXT NOT NULL,
  channel TEXT,
  status TEXT NOT NULL DEFAULT 'sheet_draft',      -- candidate | sheet_draft | approved | rendered | uploaded_private | published
  review_status TEXT NOT NULL DEFAULT 'pending',   -- pending | approved | changes_requested
  sheet_json TEXT NOT NULL,
  hook_text TEXT,
  hook_style TEXT,                                 -- structure of the sheet (hook_flashforward, cold_open_question, ...)
  value_add_layers_json TEXT,
  template_signature TEXT,
  lint_json TEXT,
  qa_json TEXT,
  work_dir TEXT,
  preview_path TEXT,
  final_path TEXT,
  clip_row_id INTEGER,                             -- clips.id once the final render is registered
  video_id TEXT,                                   -- YouTube id after the private upload
  created_at TEXT,
  updated_at TEXT,
  approved_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_prod_sheets_status ON prod_sheets(status);
CREATE INDEX IF NOT EXISTS idx_prod_sheets_batch ON prod_sheets(batch_id);
CREATE TABLE IF NOT EXISTS stats_extra (
  video_id TEXT PRIMARY KEY,
  avg_view_duration_s REAL,
  viewed_pct REAL,                                 -- % viewed (not swiped away), from Studio analytics
  recorded_at TEXT,
  source TEXT                                      -- manual | csv
);
