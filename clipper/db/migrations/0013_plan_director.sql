-- 0013_plan_director: Director v2 data per plan candidate (opening rubric, teaser decision, hooks, the owner pick). Additive, old plans keep NULL. Rollback: not needed, the columns are ignored.
ALTER TABLE plan_candidates ADD COLUMN director_json TEXT;
ALTER TABLE plan_candidates ADD COLUMN opening_pick_json TEXT;
ALTER TABLE plan_hooks ADD COLUMN meta_json TEXT;
