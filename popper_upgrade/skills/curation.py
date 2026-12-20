from dataclasses import dataclass, field

from popper_upgrade.skills.curator import ERROR_REASON_PREFIX, CuratorDecision

PRECEDENT_COUNT = 5


@dataclass
class CurationResult:
    approved_ids: set[str]
    rejected_ids: set[str]
    decisions: list[CuratorDecision]
    overrides: dict[str, bool] = field(default_factory=dict)
    cached_ids: set[str] = field(default_factory=set)


def apply_overrides(result, overrides):
    known = {decision.skill_id for decision in result.decisions}
    applied = {skill_id: approve for skill_id, approve in overrides.items() if skill_id in known}
    approved = (result.approved_ids | {i for i, approve in applied.items() if approve}) - {
        i for i, approve in applied.items() if not approve
    }
    rejected = (result.rejected_ids | {i for i, approve in applied.items() if not approve}) - {
        i for i, approve in applied.items() if approve
    }
    return CurationResult(approved, rejected, result.decisions, applied, result.cached_ids)


def cached_decisions(rows):
    cached = {}
    for row in rows:
        if row["skill_id"] in cached or row["reason"].startswith(ERROR_REASON_PREFIX):
            continue
        cached[row["skill_id"]] = CuratorDecision(row["skill_id"], row["verdict"] == "approve", row["reason"], {})
    return cached


def curate_before_run(source, curator, context, overrides=None, cached=None):
    skills = source.list_skills(True)
    reused = {skill.id: cached[skill.id] for skill in skills if skill.id in (cached or {})}
    precedents = {
        skill.id: [
            example
            for example in source.similar_decisions(skill.applicability, PRECEDENT_COUNT)
            if example.skill.id != skill.id
        ]
        for skill in skills
        if skill.id not in reused
    }
    if reused:
        fresh = curator.curate_for_run(skills, context, precedents, skip=set(reused))
    else:
        fresh = curator.curate_for_run(skills, context, precedents)
    by_id = {**reused, **{decision.skill_id: decision for decision in fresh}}
    decisions = [by_id[skill.id] for skill in skills if skill.id in by_id]
    result = CurationResult(
        {d.skill_id for d in decisions if d.approved},
        {d.skill_id for d in decisions if not d.approved},
        decisions,
        cached_ids=set(reused),
    )
    return apply_overrides(result, overrides) if overrides else result
