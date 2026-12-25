-- 0008_clip_draft: unsaved-edit safety. The drawer autosaves title / description / hashtags here (database only, no YouTube call); upload and publish use it,
-- so what the user typed is what gets uploaded (never a slug or a generated fallback). Idempotent. Rollback: ALTER TABLE clips DROP COLUMN draft_json;
ALTER TABLE clips ADD COLUMN draft_json TEXT;
