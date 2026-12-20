from popper_upgrade.skills.context import RunContext
from popper_upgrade.skills.curation import CurationResult, apply_overrides, cached_decisions, curate_before_run
from popper_upgrade.skills.curator import CRITERIA, CuratorDecision
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.fakes import FakeCurator


class _Source:
    def __init__(self, skills):
        self._skills = skills

    def list_skills(self, approved=True):
        return list(self._skills)

    def similar_decisions(self, text, k=5):
        return []


def _skill(skill_id):
    return Skill(skill_id, f"applicability {skill_id}", "t", "", "d", "src", approved=True)


def _context():
    return RunContext(["H"], "social science", [])


def _row(skill_id, verdict, reason="r"):
    return {"skill_id": skill_id, "verdict": verdict, "reason": reason}


def test_cached_decisions_keep_the_first_valid_row_per_skill():
    cached = cached_decisions(
        [
            _row("s1", "reject", "curator error: boom"),
            _row("s1", "approve", "first"),
            _row("s1", "reject", "second"),
            _row("s2", "reject", "no"),
        ]
    )

    assert set(cached) == {"s1", "s2"}
    assert (cached["s1"].approved, cached["s1"].reason) == (True, "first")
    assert (cached["s2"].approved, cached["s2"].reason) == (False, "no")


def test_cached_skills_skip_the_curator_and_merge_in_library_order():
    curator = FakeCurator(rejected={"s2"})
    source = _Source([_skill("s1"), _skill("s2"), _skill("s3")])
    cached = {"s1": CuratorDecision("s1", False, "cached no", {}), "s3": CuratorDecision("s3", True, "cached yes", {})}

    result = curate_before_run(source, curator, _context(), cached=cached)

    assert curator.skipped == [{"s1", "s3"}]
    assert [d.skill_id for d in result.decisions] == ["s1", "s2", "s3"]
    assert result.approved_ids == {"s3"}
    assert result.rejected_ids == {"s1", "s2"}
    assert result.cached_ids == {"s1", "s3"}
    assert set(curator.run_calls[0][2]) == {"s2"}


def test_cache_entries_for_skills_outside_the_library_are_ignored():
    curator = FakeCurator()
    cached = {"gone": CuratorDecision("gone", True, "old", {})}

    result = curate_before_run(_Source([_skill("s1")]), curator, _context(), cached=cached)

    assert [d.skill_id for d in result.decisions] == ["s1"]
    assert result.cached_ids == set()


def test_without_a_cache_the_curator_is_called_as_before():
    curator = FakeCurator()

    result = curate_before_run(_Source([_skill("s1")]), curator, _context())

    assert curator.skipped == [set()]
    assert result.approved_ids == {"s1"}
    assert result.cached_ids == set()


def test_overrides_keep_the_cached_ids():
    decisions = [CuratorDecision("s1", False, "r", dict.fromkeys(CRITERIA, False))]
    result = CurationResult(set(), {"s1"}, decisions, cached_ids={"s1"})

    assert apply_overrides(result, {"s1": True}).cached_ids == {"s1"}
