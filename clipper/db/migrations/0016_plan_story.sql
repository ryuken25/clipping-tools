-- 0016_plan_story: Story4 per plan candidate (the story document of the composer, and the owner switch auto/story4/off with NULL meaning follow the template). Additive, old plans keep NULL and behave as before.
ALTER TABLE plan_candidates ADD COLUMN story_json TEXT;
ALTER TABLE plan_candidates ADD COLUMN story_mode TEXT;
