-- 0010_clip_plans: "pilih momen & hook sebelum render". auto_clip.py --stage plan stores the Director's candidates + 4 hook options per candidate here and stops;
-- the owner reviews them in the dashboard, then auto_clip.py --stage render --plan <id> renders ONLY the chosen ones (range locked, hook / teaser / title as chosen).
-- Rollback (nothing else depends on it): DROP TABLE plan_hooks, then plan_candidates, then clip_plans.
CREATE TABLE IF NOT EXISTS clip_plans(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT,
  source_id TEXT,
  source_url TEXT,
  source_title TEXT,
  template TEXT,
  n_requested INTEGER,
  created_at TEXT,
  updated_at TEXT,
  expires_at TEXT,
  status TEXT NOT NULL DEFAULT 'awaiting_choice' CHECK(status IN ('awaiting_choice','rendering','done','expired','cancelled')),
  render_job_id TEXT,
  cost_usd REAL DEFAULT 0,
  meta_json TEXT
);
CREATE INDEX IF NOT EXISTS ix_clip_plans_status ON clip_plans(status, created_at);

CREATE TABLE IF NOT EXISTS plan_candidates(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  plan_id INTEGER NOT NULL REFERENCES clip_plans(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  cand_key TEXT,
  start_s REAL NOT NULL,
  end_s REAL NOT NULL,
  score REAL,
  reason TEXT,
  title_hint TEXT,
  transcript_excerpt TEXT,
  speakers_json TEXT,
  risk_flags_json TEXT,
  duration_ok INTEGER NOT NULL DEFAULT 1,
  selected INTEGER NOT NULL DEFAULT 0,
  user_start_s REAL,
  user_end_s REAL,
  hook_choice_id INTEGER,
  teaser_text TEXT,
  title_text TEXT,
  linked INTEGER NOT NULL DEFAULT 1,
  template_override TEXT,
  clip_id INTEGER,
  custom INTEGER NOT NULL DEFAULT 0,
  ai_json TEXT,
  render_status TEXT,
  render_error TEXT,
  slug TEXT
);
CREATE INDEX IF NOT EXISTS ix_plan_cand_plan ON plan_candidates(plan_id, idx);

CREATE TABLE IF NOT EXISTS plan_hooks(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id INTEGER NOT NULL REFERENCES plan_candidates(id) ON DELETE CASCADE,
  text TEXT NOT NULL,
  angle TEXT,
  source TEXT NOT NULL CHECK(source IN ('ai','user')),
  headline TEXT,
  emph_json TEXT,
  span_json TEXT,
  quote TEXT,
  created_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_plan_hooks_cand ON plan_hooks(candidate_id, id);
