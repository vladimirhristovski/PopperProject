import json
from dataclasses import replace

import pytest

from popper_upgrade.db.bundle import BundleSink
from popper_upgrade.db.snapshot import SnapshotSkillSource
from popper_upgrade.eval.learning import (
    FREEZE_INFO,
    FROZEN_SNAPSHOT,
    LearningSink,
    bundle_learning,
    freeze_bundle,
    open_library,
)
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.fakes import FakeEmbedder, write_snapshot


def _skill(skill_id, text, hypothesis="train hypothesis", approved=None):
    return Skill(skill_id, text, "template", "", "social science", hypothesis, approved=approved)


def _setup(tmp_path, base_skills=()):
    embedder = FakeEmbedder()
    path = write_snapshot(tmp_path / "snapshot.json", list(base_skills), embedder)
    bundle = tmp_path / "bundle"
    library = open_library(path, bundle, embedder)
    sink = BundleSink(bundle, library)
    return path, bundle, embedder, library, sink


def _decision(skill_id, verdict, trigger="entry"):
    return {"skill_id": skill_id, "trigger": trigger, "decider": "curator", "verdict": verdict, "reason": "r"}


def _learn(sink, skill, verdict):
    learned = LearningSink(sink, sink._snapshot)
    assert learned.add_candidate_skill(skill) == skill.id
    learned.add_skill_decision(_decision(skill.id, verdict))
    return learned


def test_approved_candidate_joins_the_library_immediately(tmp_path):
    _, _, _, library, sink = _setup(tmp_path)

    _learn(sink, _skill("c1", "compare groups"), "approve")

    assert [skill.id for skill in library.list_skills(True)] == ["c1"]
    assert library.list_skills(True)[0].approved is True
    assert library.retrieve_scored("compare groups", 3)[0][0].id == "c1"


def test_rejected_candidate_stays_out_of_the_library(tmp_path):
    _, _, _, library, sink = _setup(tmp_path)

    _learn(sink, _skill("c1", "compare groups"), "reject")

    assert library.list_skills(True) == []


def test_library_is_rebuilt_from_the_bundle_on_resume(tmp_path):
    path, bundle, embedder, _, sink = _setup(tmp_path)
    _learn(sink, _skill("c1", "compare groups"), "approve")
    _learn(sink, _skill("c2", "test a trend over time"), "reject")

    reopened = open_library(path, bundle, embedder)

    assert [skill.id for skill in reopened.list_skills(True)] == ["c1"]
    assert reopened.snapshot_id == "snap-1"


def test_freeze_adds_learned_skills_with_their_own_id_and_hash(tmp_path):
    base = _skill("b1", "base skill", hypothesis="other", approved=True)
    path, bundle, embedder, _, sink = _setup(tmp_path, [base])
    _learn(sink, _skill("c1", "compare groups"), "approve")

    frozen = freeze_bundle(path, bundle, embedder)

    assert isinstance(frozen, SnapshotSkillSource)
    assert frozen.snapshot_id != "snap-1"
    assert {skill.id for skill in frozen.list_skills(True)} == {"b1", "c1"}
    info = json.loads((bundle / FREEZE_INFO).read_text(encoding="utf-8"))
    assert info["snapshot_id"] == frozen.snapshot_id
    assert info["base_snapshot_id"] == "snap-1"
    assert (info["candidates"], info["learned_skills"], info["approved_skills"]) == (1, 1, 2)
    assert info["empty_library"] is False
    assert len(info["content_hash"]) == 64
    assert sorted(info["skill_ids"]) == ["b1", "c1"]
    assert (bundle / FROZEN_SNAPSHOT).exists()


def test_freeze_is_deterministic_for_the_same_learned_skills(tmp_path):
    path, bundle, embedder, _, sink = _setup(tmp_path)
    _learn(sink, _skill("c1", "compare groups"), "approve")

    first = freeze_bundle(path, bundle, embedder)
    second = freeze_bundle(path, bundle, embedder)

    assert first.snapshot_id == second.snapshot_id


def test_zero_approved_skills_flags_an_empty_library(tmp_path):
    path, bundle, embedder, _, sink = _setup(tmp_path)
    _learn(sink, _skill("c1", "compare groups"), "reject")

    frozen = freeze_bundle(path, bundle, embedder)

    assert frozen.list_skills(True) == []
    info = json.loads((bundle / FREEZE_INFO).read_text(encoding="utf-8"))
    assert (info["candidates"], info["learned_skills"], info["approved_skills"]) == (1, 0, 0)
    assert info["empty_library"] is True


def test_freeze_with_no_candidates_at_all(tmp_path):
    path, bundle, embedder, _, _ = _setup(tmp_path)
    bundle.mkdir(exist_ok=True)

    frozen = freeze_bundle(path, bundle, embedder)

    assert frozen.list_skills(True) == []
    assert json.loads((bundle / FREEZE_INFO).read_text(encoding="utf-8"))["empty_library"] is True


def test_bundle_learning_exposes_source_sink_and_freeze(tmp_path):
    path, bundle, embedder, library, sink = _setup(tmp_path)

    learning = bundle_learning(path, bundle, embedder, library, sink)

    assert learning.source is library
    assert isinstance(learning.sink, LearningSink)
    assert learning.freeze().snapshot_id


def test_db_freeze_is_taken_once_per_learning_experiment(tmp_path, monkeypatch):
    import popper_upgrade.db.snapshot as snapshot_module
    from popper_upgrade.eval.learning import db_learning

    embedder = FakeEmbedder()
    exports = []

    def export(conn, path):
        exports.append(path)
        write_snapshot(path, [], embedder, snapshot_id=f"snap-{len(exports)}")

    monkeypatch.setattr(snapshot_module, "export_snapshot", export)
    monkeypatch.setattr("popper_upgrade.db.skills_repo.SkillRepository", lambda conn, emb: object())
    learning = db_learning(object(), embedder, object(), tmp_path / "snapshots")

    first = learning.freeze("learn-1")
    again = learning.freeze("learn-1")
    other = learning.freeze("learn-2")

    assert (first.snapshot_id, again.snapshot_id, other.snapshot_id) == ("snap-1", "snap-1", "snap-2")
    assert len(exports) == 2


def test_bundle_reports_the_errors_of_completed_runs_of_one_experiment(tmp_path):
    _, _, _, _, sink = _setup(tmp_path)
    failed = sink.create_run({"experiment_id": "e1"})
    sink.finish_run(failed, {"error": "learning failed: boom"})
    clean = sink.create_run({"experiment_id": "e1"})
    sink.finish_run(clean, {})
    crashed = sink.create_run({"experiment_id": "e1"})
    sink.finish_run(crashed, {"status": "error", "error": "crash"})
    other = sink.create_run({"experiment_id": "e2"})
    sink.finish_run(other, {"error": "learning failed: other"})
    sink.create_run({"experiment_id": "e1"})

    assert sorted(sink.completed_run_errors("e1"), key=str) == [None, "learning failed: boom"]


def test_the_guard_reads_learn_errors_through_the_learning_sink_and_the_bundle(tmp_path):
    from popper_upgrade.eval.run_experiment import LearningFailed, _check_learning

    path, bundle, embedder, library, sink = _setup(tmp_path)
    learning = bundle_learning(path, bundle, embedder, library, sink)
    base = SnapshotSkillSource(path, embedder)
    for _ in range(3):
        run_id = learning.sink.create_run({"experiment_id": "learn-1"})
        learning.sink.finish_run(run_id, {"error": "learning failed: boom"})

    with pytest.raises(LearningFailed, match="boom"):
        _check_learning(learning, base, "learn-1")

    _learn(sink, _skill("c1", "compare groups"), "approve")
    _check_learning(learning, base, "learn-1")


def test_bundle_summarises_candidates_and_design_reviews_of_the_completed_runs_of_one_experiment(tmp_path):
    _, _, _, _, sink = _setup(tmp_path)
    first = sink.create_run({"experiment_id": "e1"})
    sink.add_design_reviews(
        first,
        [
            {"round": 1, "attempt": 1, "proposal": "p", "approved": False, "reason": "r"},
            {"round": 1, "attempt": 2, "proposal": "q", "approved": True, "reason": "r"},
        ],
    )
    sink.add_candidate_skill(replace(_skill("c1", "compare groups"), source_run_id=first))
    sink.finish_run(first, {})
    second = sink.create_run({"experiment_id": "e1"})
    sink.add_design_reviews(second, [{"round": 1, "attempt": 1, "proposal": "p", "approved": True, "reason": "r"}])
    sink.finish_run(second, {})
    other = sink.create_run({"experiment_id": "e2"})
    sink.add_design_reviews(other, [{"round": 1, "attempt": 1, "proposal": "p", "approved": False, "reason": "r"}])
    sink.add_candidate_skill(replace(_skill("c2", "regress on covariates"), source_run_id=other))
    sink.finish_run(other, {})
    running = sink.create_run({"experiment_id": "e1"})
    sink.add_design_reviews(running, [{"round": 1, "attempt": 1, "proposal": "p", "approved": False, "reason": "r"}])

    summary = sink.learn_summary("e1")

    assert summary["candidates"] == 1
    assert sorted((row["attempt"], row["approved"]) for row in summary["reviews"]) == [(1, False), (1, True), (2, True)]
    assert sink.learn_summary("missing") == {
        "candidates": 0,
        "reviews": [],
        "reviewer_errors": 0,
        "unreviewed": 0,
        "curator_errors": 0,
    }


def test_bundle_summary_sums_reviewer_and_curator_errors_of_completed_runs_of_one_experiment(tmp_path):
    _, _, _, _, sink = _setup(tmp_path)
    for experiment, result in (
        ("e1", {"reviewer_errors": 3, "reviewer_unreviewed": 1, "curator_errors": 2}),
        ("e1", {"reviewer_errors": 6, "reviewer_unreviewed": 2}),
        ("e1", {}),
        ("e2", {"reviewer_errors": 9, "reviewer_unreviewed": 3, "curator_errors": 4}),
    ):
        sink.finish_run(sink.create_run({"experiment_id": experiment}), result)
    sink.create_run({"experiment_id": "e1", "reviewer_errors": 30})

    summary = sink.learn_summary("e1")

    assert (summary["reviewer_errors"], summary["unreviewed"], summary["curator_errors"]) == (9, 3, 2)


def _config(hypothesis, **extra):
    return {"experiment_id": "e1", "model_name": "m", "arm": "a", "hypothesis": hypothesis, **extra}


def test_bundle_lists_the_learn_runs_that_only_errored(tmp_path):
    _, _, _, _, sink = _setup(tmp_path)
    sink.finish_run(sink.create_run(_config("h1")), {"status": "error", "error": "first"})
    sink.finish_run(sink.create_run(_config("h1")), {})
    sink.finish_run(sink.create_run(_config("h2")), {"status": "error", "error": "old"})
    sink.finish_run(sink.create_run(_config("h2")), {"status": "error", "error": "newest"})
    sink.finish_run(sink.create_run({**_config("h3"), "experiment_id": "e2"}), {"status": "error", "error": "other"})
    sink.create_run(_config("h4"))

    assert sink.failed_runs("e1") == {("m", "a", None, "h2", None, False): "newest"}
    assert sink.failed_runs("missing") == {}


def test_the_learning_sink_forwards_the_summary_to_the_bundle(tmp_path):
    path, bundle, embedder, library, sink = _setup(tmp_path)
    learning = bundle_learning(path, bundle, embedder, library, sink)
    run_id = learning.sink.create_run({"experiment_id": "learn-1"})
    review = {"round": 1, "attempt": 1, "proposal": "p", "approved": True, "reason": "r"}
    learning.sink.add_design_reviews(run_id, [review])
    learning.sink.finish_run(run_id, {})

    assert learning.sink.learn_summary("learn-1") == {
        "candidates": 0,
        "reviews": [{"attempt": 1, "approved": True}],
        "reviewer_errors": 0,
        "unreviewed": 0,
        "curator_errors": 0,
    }


def test_empty_freezes_of_different_rounds_get_different_snapshot_ids(tmp_path):
    path, bundle, embedder, _, _ = _setup(tmp_path)
    bundle.mkdir(exist_ok=True)

    first = freeze_bundle(path, bundle, embedder, key="round-1")
    second = freeze_bundle(path, bundle, embedder, key="round-2")

    assert first.snapshot_id != second.snapshot_id
    assert first.snapshot_id != "snap-1"


def test_freeze_with_the_same_key_is_deterministic(tmp_path):
    path, bundle, embedder, _, sink = _setup(tmp_path)
    _learn(sink, _skill("c1", "compare groups"), "approve")

    first = freeze_bundle(path, bundle, embedder, key="round-1")
    second = freeze_bundle(path, bundle, embedder, key="round-1")

    assert first.snapshot_id == second.snapshot_id


def test_bundle_learning_freeze_key_reaches_the_snapshot_id(tmp_path):
    path, bundle, embedder, library, sink = _setup(tmp_path)
    bundle.mkdir(exist_ok=True)

    keyed = bundle_learning(path, bundle, embedder, library, sink).freeze("learn-7")

    assert keyed.snapshot_id == freeze_bundle(path, bundle, embedder, key="learn-7").snapshot_id
