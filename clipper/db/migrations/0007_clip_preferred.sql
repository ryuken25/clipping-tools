-- 0007_clip_preferred: the user can pin which member of a clip's version group is the visible one (POST /api/clips/<id>/versions/<other>/prefer). Idempotent (the runner ignores "duplicate column name").
-- Rollback (manual, nothing else depends on it): ALTER TABLE clips DROP COLUMN preferred;
-- Nothing is deleted: clip_versions.compute_groups reads it first (preferred > upload > derived-and-newest > outputs-final > newest); regroup never writes it.
ALTER TABLE clips ADD COLUMN preferred INTEGER DEFAULT 0;
