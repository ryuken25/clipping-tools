-- 0012_plan_teaser_off: a candidate can be rendered WITHOUT the opening teaser (the clip starts straight on its first sentence). Additive. Rollback: not needed (column is ignored).
ALTER TABLE plan_candidates ADD COLUMN teaser_off INTEGER NOT NULL DEFAULT 0;
