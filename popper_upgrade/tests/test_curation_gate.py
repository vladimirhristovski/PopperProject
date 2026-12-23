import json
import tarfile
from types import SimpleNamespace

import pytest

import popper_upgrade.run as run_module
from cluster import job as job_module
from popper_upgrade.skills.curator import CRITERIA, CuratorDecision
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.fakes import HYPOTHESES, FakeCurator, FakeExtractor, write_job

TRAIN = ["train one", "train two"]
FIRST, SECOND = (row["text"] for row in HYPOTHESES[:2])


@pytest.fixture
def gate(job_env, monkeypatch):
    skill = Skill("x", "compare groups", "template", "", "social science", "train one")
    state = SimpleNamespace(judged=[], reject=set(), broken=set())

    class Curator(FakeCurator):
        def curate_for_run(self, skills, context, precedents, skip=frozenset()):
            hypothesis = context.hypotheses[0]
            decisions = []
            for item in skills:
                if item.id in skip:
                    continue
                state.judged.append(hypothesis)
                approved = hypothesis not in state.reject | state.broken
                reason = "curator error: model down" if hypothesis in state.broken else "needs ratings"
                decisions.append(CuratorDecision(item.id, approved, reason, dict.fromkeys(CRITERIA, approved)))
            return decisions

    monkeypatch.setattr(run_module, "SkillCurator", lambda llm, **kwargs: Curator())
    monkeypatch.setattr(run_module, "SkillExtractor", lambda llm, **kwargs: FakeExtractor([skill]))
    monkeypatch.setattr(job_module, "_fake_backend", lambda: False)
    job = write_job(
        job_env.tmp_path / "jobs" / "learn",
        name="learn",
        arms=("baseline", "skills", "skills_reviewer"),
        train=TRAIN,
    )
    state.run = lambda: job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1)
    state.marker = job_env.workdir / job_module.FAILED_MARKER
    state.env = job_env
    return state


def _lines(workdir, name):
    path = workdir / "bundle" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _evaluated(state):
    return [hypothesis for hypothesis in state.env.popper.validations if hypothesis not in TRAIN]


def test_a_hypothesis_left_without_a_usable_skill_stops_the_job_before_evaluation(gate):
    gate.reject = {SECOND}

    assert gate.run() != 0

    reason = gate.marker.read_text(encoding="utf-8")
    assert f"'{SECOND}': needs ratings" in reason and FIRST not in reason
    assert "the skill arms would equal the baseline" in reason
    assert _evaluated(gate) == []


def test_each_hypothesis_is_judged_once_and_both_skill_arms_share_the_decision(gate):
    assert gate.run() == 0

    assert sorted(text for text in gate.judged if text not in TRAIN) == sorted([FIRST, SECOND])
    roles = [row for row in _lines(gate.env.workdir, "run_skills.jsonl") if row["role"] == "injected"]
    runs = {row["id"]: row for row in _lines(gate.env.workdir, "runs.jsonl")}
    injected = {(runs[row["run_id"]]["arm"], runs[row["run_id"]]["hypothesis"]) for row in roles}
    assert {(arm, text) for arm in ("skills", "skills_reviewer") for text in (FIRST, SECOND)} <= injected
    archive = sorted(gate.env.workdir.glob("popper_results_*.tar.gz"))[-1]
    with tarfile.open(archive) as tar:
        member = next(name for name in tar.getnames() if name.endswith("/skill_decisions.jsonl"))
        shipped = [json.loads(line) for line in tar.extractfile(member).read().decode().splitlines()]
    assert {row["hypothesis"] for row in shipped if "hypothesis" in row} == {FIRST, SECOND}


def test_judge_errors_are_retryable_and_the_next_submission_judges_only_what_failed(gate):
    gate.broken = {SECOND}

    assert gate.run() != 0

    assert not gate.marker.exists()
    retries = json.loads((gate.env.workdir / job_module.RETRIES_FILE).read_text(encoding="utf-8"))
    assert retries == {"judge": 1}
    assert _evaluated(gate) == []
    gate.broken, gate.judged[:] = set(), []

    assert gate.run() == 0

    assert gate.judged == [SECOND]
    assert set(_evaluated(gate)) == {FIRST, SECOND}


def test_a_resumed_job_does_not_judge_the_frozen_library_again(gate):
    assert gate.run() == 0
    (gate.env.workdir / job_module.DONE_MARKER).unlink()
    gate.judged[:] = []

    assert gate.run() == 0

    assert gate.judged == []
