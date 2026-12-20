alter table runs.runs add column split text;
alter table runs.runs add column reviewer_errors integer;
alter table runs.runs add column reviewer_unreviewed integer;
alter table runs.runs add column finish_reasons jsonb;
alter table runs.runs add column n_length integer;

alter table runs.design_reviews add column prompt_version_id uuid references registry.prompt_versions (id);
