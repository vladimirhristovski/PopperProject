import threading
import uuid

import pytest

from popper_upgrade.db.connection import connect
from popper_upgrade.db.registry_repo import RegistryRepository
from popper_upgrade.db.runs_repo import RunRepository
from popper_upgrade.db.skills_repo import SkillRepository
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.fakes import FakeEmbedder, run_config

pytestmark = pytest.mark.db


def make_repo(conn):
    return RunRepository(conn, SkillRepository(conn, FakeEmbedder()))


def test_run_lifecycle_round_trip(db):
    repo = make_repo(db)
    skill_id = repo.add_candidate_skill(
        Skill(
            id=str(uuid.uuid4()),
            applicability="A",
            design_template="t",
            preconditions="",
            domain="",
            source_hypothesis="",
        )
    )

    run_id = repo.create_run(run_config())
    assert repo.get_run(run_id)["status"] == "running"
    repo.add_run_skills(run_id, [{"skill_id": skill_id, "role": "injected", "round": 1, "similarity": 0.8}])
    repo.add_run_skills(run_id, [{"skill_id": skill_id, "role": "curator_approved", "round": None, "similarity": None}])
    repo.add_design_reviews(
        run_id,
        [{"round": 1, "attempt": 1, "proposal": "p", "approved": False, "reason": "r", "overridden": False}],
    )
    decision_id = repo.add_skill_decision(
        {
            "skill_id": skill_id,
            "run_id": run_id,
            "trigger": "pre_run",
            "decider": "curator",
            "verdict": "approve",
            "reason": "ok",
        }
    )
    repo.finish_run(run_id, {"res": True, "res_stat": 12.5, "n_tests": 2, "parsed_result": {"conclusion": True}})

    run = repo.get_run(run_id)
    assert run["status"] == "completed"
    assert run["res"] is True
    assert run["res_stat"] == 12.5
    assert run["parsed_result"] == {"conclusion": True}
    assert run["datasets"] == ["winobias_answers"]
    assert run["finished_at"] is not None
    assert {(r["role"], r["round"]) for r in repo.run_skills(run_id)} == {("injected", 1), ("curator_approved", None)}
    assert repo.design_reviews(run_id)[0]["reason"] == "r"
    assert decision_id
    assert [r["id"] for r in repo.list_runs({"arm": "baseline"})] == [run_id]
    assert repo.list_runs({"arm": "other"}) == []


def test_finish_run_rejects_unknown_columns(db):
    repo = make_repo(db)
    run_id = repo.create_run(run_config())

    with pytest.raises(ValueError):
        repo.finish_run(run_id, {"bogus": 1})


def test_concurrent_writers_both_persist(dsn):
    run_ids = []
    errors = []

    def worker(label):
        conn = connect(dsn)
        try:
            repo = make_repo(conn)
            run_id = repo.create_run(run_config(hypothesis=label))
            repo.finish_run(run_id, {"res": True})
            conn.commit()
            run_ids.append(run_id)
        except Exception as e:
            errors.append(e)
        finally:
            conn.close()

    threads = [threading.Thread(target=worker, args=(f"concurrent-{i}",)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check = connect(dsn)
    try:
        stored = check.execute(
            "select id::text as id from runs.runs where id::text = any(%s::text[])", (run_ids,)
        ).fetchall()
    finally:
        check.execute("delete from runs.runs where hypothesis like 'concurrent-%'")
        check.commit()
        check.close()

    assert errors == []
    assert len(run_ids) == 2
    assert {r["id"] for r in stored} == set(run_ids)


def _decision(skill_id, trigger, verdict, run_id=None):
    return {
        "skill_id": skill_id,
        "run_id": run_id,
        "trigger": trigger,
        "decider": "curator",
        "verdict": verdict,
        "reason": f"{trigger} {verdict}",
    }


def test_entry_decision_sets_library_flag_and_pre_run_does_not(db):
    skills = SkillRepository(db, FakeEmbedder())
    repo = RunRepository(db, skills)
    skill_id = repo.add_candidate_skill(
        Skill(
            id=str(uuid.uuid4()),
            applicability="E",
            design_template="t",
            preconditions="",
            domain="",
            source_hypothesis="",
        )
    )
    run_id = repo.create_run(run_config())

    repo.add_skill_decision(_decision(skill_id, "pre_run", "reject", run_id))
    assert skills.get(skill_id).approved is None

    repo.add_skill_decision(_decision(skill_id, "entry", "approve"))
    stored = skills.get(skill_id)
    assert (stored.approved, stored.decided_by, stored.decision_reason) == (True, "curator", "entry approve")

    repo.add_skill_decision(_decision(skill_id, "pre_run", "reject", run_id))
    assert skills.get(skill_id).approved is True


def test_run_cost_is_stored_and_listed_per_model(db):
    repo = make_repo(db)
    first = repo.create_run({**run_config(), "model_name": "paid-model"})
    second = repo.create_run({**run_config(), "model_name": "paid-model"})
    other = repo.create_run({**run_config(), "model_name": "other-model"})
    repo.create_run({**run_config(), "model_name": "paid-model"})
    repo.finish_run(first, {"tokens_in": 10, "cost_usd": 0.25})
    repo.finish_run(second, {"status": "error", "cost_usd": 0.5})
    repo.finish_run(other, {"cost_usd": 9.0})

    assert repo.get_run(first)["cost_usd"] == 0.25
    assert sorted(repo.model_costs("paid-model"), key=lambda row: row[0]) == [
        ("completed", 0.25, "baseline"),
        ("error", 0.5, "baseline"),
        ("running", None, "baseline"),
    ]
    assert repo.model_costs("never-ran") == []


def test_run_cost_must_not_be_negative(db):
    import psycopg

    repo = make_repo(db)
    run_id = repo.create_run(run_config())

    with pytest.raises(psycopg.errors.CheckViolation):
        repo.finish_run(run_id, {"cost_usd": -1.0})


def test_learn_summary_counts_candidates_and_reviews_of_completed_runs_of_one_experiment(db):
    repo = make_repo(db)
    experiment_id, other_id = str(uuid.uuid4()), str(uuid.uuid4())
    for identifier in (experiment_id, other_id):
        repo.create_experiment({"id": identifier, "name": "learn", "spec": {}, "status": "open"})
    review = {"round": 1, "proposal": "p", "reason": "r", "overridden": False}
    done = repo.create_run(run_config(experiment_id=experiment_id))
    repo.add_design_reviews(
        done, [{**review, "attempt": 1, "approved": False}, {**review, "attempt": 2, "approved": True}]
    )
    repo.add_candidate_skill(Skill(str(uuid.uuid4()), "A", "t", "", "", "", source_run_id=done))
    repo.finish_run(done, {})
    running = repo.create_run(run_config(experiment_id=experiment_id))
    repo.add_design_reviews(running, [{**review, "attempt": 1, "approved": True}])
    other = repo.create_run(run_config(experiment_id=other_id))
    repo.add_design_reviews(other, [{**review, "attempt": 1, "approved": True}])
    repo.finish_run(other, {})

    summary = repo.learn_summary(experiment_id)

    assert summary["candidates"] == 1
    assert sorted((row["attempt"], row["approved"]) for row in summary["reviews"]) == [(1, False), (2, True)]


def test_learn_summary_sums_reviewer_and_curator_errors_of_completed_runs_of_one_experiment(db):
    repo = make_repo(db)
    experiment_id, other_id = str(uuid.uuid4()), str(uuid.uuid4())
    for identifier in (experiment_id, other_id):
        repo.create_experiment({"id": identifier, "name": "learn", "spec": {}, "status": "open"})
    repo.finish_run(
        repo.create_run(run_config(experiment_id=experiment_id)),
        {"reviewer_errors": 3, "reviewer_unreviewed": 1, "curator_errors": 2},
    )
    repo.finish_run(
        repo.create_run(run_config(experiment_id=experiment_id)), {"reviewer_errors": 6, "reviewer_unreviewed": 2}
    )
    repo.finish_run(repo.create_run(run_config(experiment_id=experiment_id)), {})
    repo.finish_run(
        repo.create_run(run_config(experiment_id=other_id)),
        {"reviewer_errors": 9, "reviewer_unreviewed": 3, "curator_errors": 4},
    )
    repo.create_run(run_config(experiment_id=experiment_id))

    summary = repo.learn_summary(experiment_id)

    assert (summary["reviewer_errors"], summary["unreviewed"], summary["curator_errors"]) == (9, 3, 2)
    other = repo.learn_summary(other_id)
    assert (other["reviewer_errors"], other["unreviewed"], other["curator_errors"]) == (9, 3, 4)
    assert repo.learn_summary(str(uuid.uuid4()))["unreviewed"] == 0


def test_failed_runs_lists_the_runs_that_only_errored(db):
    repo = make_repo(db)
    experiment_id = str(uuid.uuid4())
    repo.create_experiment({"id": experiment_id, "name": "learn", "spec": {}, "status": "open"})

    def run(hypothesis, result=None):
        run_id = repo.create_run(run_config(experiment_id=experiment_id, hypothesis=hypothesis))
        if result is not None:
            repo.finish_run(run_id, result)

    run("H1", {"status": "error", "error": "first"})
    run("H1", {})
    run("H2", {"status": "error", "error": "boom"})
    run("H3")

    failed = repo.failed_runs(experiment_id)

    assert [(key[3], error) for key, error in failed.items()] == [("H2", "boom")]
    assert repo.failed_runs(str(uuid.uuid4())) == {}


def test_curation_decisions_are_scoped_and_ordered(db):
    repo = make_repo(db)
    skill_ids = [
        repo.add_candidate_skill(Skill(str(uuid.uuid4()), text, "t", "", "", "")) for text in ("CA", "CB", "CC")
    ]
    experiment_id, other_id = str(uuid.uuid4()), str(uuid.uuid4())
    for identifier in (experiment_id, other_id):
        repo.create_experiment({"id": identifier, "name": "curation", "spec": {}, "status": "open"})
    mine = repo.create_run(run_config(experiment_id=experiment_id, hypothesis="H1"))
    same_experiment_other_hypothesis = repo.create_run(run_config(experiment_id=experiment_id, hypothesis="H2"))
    other_experiment = repo.create_run(run_config(experiment_id=other_id, hypothesis="H1"))
    repo.add_skill_decision(_decision(skill_ids[0], "pre_run", "approve", mine))
    repo.add_skill_decision(_decision(skill_ids[1], "pre_run", "reject", mine))
    repo.add_skill_decision(_decision(skill_ids[2], "pre_run", "approve", same_experiment_other_hypothesis))
    repo.add_skill_decision(_decision(skill_ids[2], "pre_run", "approve", other_experiment))
    repo.add_skill_decision({**_decision(skill_ids[0], "pre_run", "reject", mine), "decider": "human", "reason": "h"})
    repo.add_skill_decision(_decision(skill_ids[0], "entry", "approve"))

    rows = repo.curation_decisions(experiment_id, "H1")

    assert [(row["skill_id"], row["verdict"]) for row in rows] == [(skill_ids[0], "approve"), (skill_ids[1], "reject")]
    assert repo.curation_decisions(experiment_id, "H3") == []


def test_run_records_split_and_reviewer_error_counts(db):
    repo = make_repo(db)
    run_id = repo.create_run(run_config(split="test"))

    repo.finish_run(
        run_id,
        {"reviewer_errors": 3, "reviewer_unreviewed": 1, "finish_reasons": {"stop": 4, "length": 1}, "n_length": 1},
    )

    run = repo.get_run(run_id)
    assert (run["split"], run["reviewer_errors"], run["reviewer_unreviewed"]) == ("test", 3, 1)
    assert (run["finish_reasons"], run["n_length"]) == ({"stop": 4, "length": 1}, 1)


def test_run_stores_the_data_sha256_of_its_tables(db):
    repo = make_repo(db)
    run_id = repo.create_run(run_config(data_sha256="a" * 64))

    assert repo.get_run(run_id)["data_sha256"] == "a" * 64
    assert repo.get_run(repo.create_run(run_config()))["data_sha256"] is None


def test_design_review_stores_its_prompt_version(db):
    repo = make_repo(db)
    version_id = RegistryRepository(db).prompt_version("reviewer", "reviewer prompt text")
    run_id = repo.create_run(run_config())

    repo.add_design_reviews(
        run_id,
        [
            {
                "round": 1,
                "attempt": 1,
                "proposal": "p",
                "approved": True,
                "reason": "r",
                "overridden": False,
                "prompt_version_id": version_id,
            }
        ],
    )

    assert repo.design_reviews(run_id)[0]["prompt_version_id"] == version_id


def test_run_stores_its_refused_file_accesses(db):
    repo = make_repo(db)
    run_id = repo.create_run(run_config(split="test"))

    repo.finish_run(run_id, {"blocked_attempts": 4, "blocked_processes": 9})

    assert repo.get_run(run_id)["blocked_attempts"] == 4
    assert repo.get_run(run_id)["blocked_processes"] == 9
    untouched = repo.get_run(repo.create_run(run_config()))
    assert untouched["blocked_attempts"] is None
    assert untouched["blocked_processes"] is None
