import json

from popper_upgrade.db.bundle import BundleSink
from popper_upgrade.db.snapshot import SnapshotSkillSource
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.fakes import FakeEmbedder, write_snapshot


def _skill(skill_id, applicability, approved=True):
    return Skill(
        id=skill_id,
        applicability=applicability,
        design_template="t",
        preconditions="",
        domain="d",
        source_hypothesis=applicability,
        approved=approved,
    )


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _sink(tmp_path, skills=()):
    embedder = FakeEmbedder()
    snapshot = SnapshotSkillSource(write_snapshot(tmp_path / "snap.json", list(skills), embedder), embedder)
    return BundleSink(tmp_path / "bundle", snapshot, git_sha="abc123"), snapshot


def test_bundle_sink_writes_jsonl_lines(tmp_path):
    sink, snapshot = _sink(tmp_path, [_skill("s1", "A")])

    run_id = sink.create_run({"hypothesis": "H", "arm": "baseline"})
    sink.add_run_skills(run_id, [{"skill_id": "s1", "role": "injected", "round": 1, "similarity": 0.5}])
    sink.add_design_reviews(run_id, [{"round": 1, "attempt": 1, "proposal": "p", "approved": True, "reason": "r"}])
    decision_id = sink.add_skill_decision(
        {"skill_id": "s1", "trigger": "pre_run", "decider": "curator", "verdict": "approve", "reason": "ok"}
    )
    sink.finish_run(run_id, {"res": True, "res_stat": 3.0})
    candidate_id = sink.add_candidate_skill(_skill("", "B", approved=None))

    bundle = tmp_path / "bundle"
    runs = _lines(bundle / "runs.jsonl")
    assert [r["status"] for r in runs] == ["running", "completed"]
    assert runs[-1]["id"] == run_id
    assert runs[-1]["res"] is True
    assert runs[-1]["library_snapshot_id"] == snapshot.snapshot_id
    assert runs[-1]["environment"] == "cluster"
    assert _lines(bundle / "run_skills.jsonl")[0]["run_id"] == run_id
    assert _lines(bundle / "design_reviews.jsonl")[0]["proposal"] == "p"
    assert _lines(bundle / "skill_decisions.jsonl")[0]["id"] == decision_id
    candidate = _lines(bundle / "candidate_skills.jsonl")[0]
    assert candidate["id"] == candidate_id
    assert len(candidate["embedding"]) == 384
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["snapshot_id"] == snapshot.snapshot_id
    assert manifest["git_sha"] == "abc123"
    assert set(manifest) == {"snapshot_id", "created_at", "git_sha", "host"}


def test_candidate_dedups_against_snapshot_and_bundle(tmp_path):
    sink, _ = _sink(tmp_path, [_skill("s1", "A", approved=False)])

    assert sink.add_candidate_skill(_skill("", "A", approved=None)) is None
    first = sink.add_candidate_skill(_skill("", "B", approved=None))
    assert first is not None
    _entry(sink, first)
    assert sink.add_candidate_skill(_skill("", "B", approved=None)) is None
    assert len(_lines(tmp_path / "bundle" / "candidate_skills.jsonl")) == 1


def _entry(sink, skill_id):
    sink.add_skill_decision(
        {"skill_id": skill_id, "trigger": "entry", "decider": "curator", "verdict": "reject", "reason": "r"}
    )


def test_a_candidate_without_an_entry_decision_does_not_block_its_re_extraction(tmp_path):
    sink, snapshot = _sink(tmp_path)
    orphan = sink.add_candidate_skill(_skill("", "B", approved=None))

    again = sink.add_candidate_skill(_skill("", "B", approved=None))
    reopened = BundleSink(tmp_path / "bundle", snapshot)
    third = reopened.add_candidate_skill(_skill("", "B", approved=None))

    assert None not in (orphan, again, third)


def test_scoped_curation_decisions_are_found_without_a_run(tmp_path):
    sink, snapshot = _sink(tmp_path)
    decision = {"skill_id": "s1", "trigger": "pre_run", "decider": "curator", "verdict": "approve", "reason": "ok"}
    sink.add_curation_decision("e1", "H1", decision)
    worker = BundleSink(tmp_path / "part", snapshot, peers=[tmp_path / "bundle"])

    expected = [{"skill_id": "s1", "verdict": "approve", "reason": "ok"}]
    assert worker.curation_decisions("e1", "H1") == expected
    assert worker.curation_decisions("e1", "H2") == []
    assert worker.curation_decisions("e2", "H1") == []


def test_candidate_dedup_survives_reopening_bundle(tmp_path):
    sink, snapshot = _sink(tmp_path)
    _entry(sink, sink.add_candidate_skill(_skill("", "B", approved=None)))

    reopened = BundleSink(tmp_path / "bundle", snapshot)

    assert reopened.add_candidate_skill(_skill("", "B", approved=None)) is None


def _pre_run(sink, run_id, skill_id, verdict, reason="r", decider="curator", trigger="pre_run"):
    return sink.add_skill_decision(
        {
            "skill_id": skill_id,
            "run_id": run_id,
            "trigger": trigger,
            "decider": decider,
            "verdict": verdict,
            "reason": reason,
        }
    )


def test_curation_decisions_are_scoped_to_experiment_and_hypothesis(tmp_path):
    sink, _ = _sink(tmp_path)
    mine = sink.create_run({"hypothesis": "H1", "arm": "skills", "experiment_id": "e1"})
    other_hypothesis = sink.create_run({"hypothesis": "H2", "arm": "skills", "experiment_id": "e1"})
    other_experiment = sink.create_run({"hypothesis": "H1", "arm": "skills", "experiment_id": "e2"})
    _pre_run(sink, mine, "s1", "approve")
    _pre_run(sink, other_hypothesis, "s2", "approve")
    _pre_run(sink, other_experiment, "s3", "approve")
    _pre_run(sink, mine, "s4", "approve", decider="human")
    _pre_run(sink, mine, "s5", "approve", trigger="entry")

    rows = sink.curation_decisions("e1", "H1")

    assert rows == [{"skill_id": "s1", "verdict": "approve", "reason": "r"}]


def test_curation_decisions_come_back_oldest_first_across_peers(tmp_path):
    (tmp_path / "a").mkdir()
    first, _ = _sink(tmp_path / "a")
    run = first.create_run({"hypothesis": "H", "arm": "skills", "experiment_id": "e1"})
    _pre_run(first, run, "s1", "reject", "early")
    peer_dir = tmp_path / "a" / "bundle"
    embedder = FakeEmbedder()
    snapshot = SnapshotSkillSource(write_snapshot(tmp_path / "snap2.json", [], embedder), embedder)
    second = BundleSink(tmp_path / "b" / "bundle", snapshot, peers=[peer_dir])
    later = second.create_run({"hypothesis": "H", "arm": "skills", "experiment_id": "e1"})
    _pre_run(second, later, "s1", "approve", "late")

    rows = second.curation_decisions("e1", "H")

    assert [row["reason"] for row in rows] == ["early", "late"]
    assert first.curation_decisions("e1", "H") == [rows[0]]


def test_bundle_sink_keeps_the_refused_file_accesses_and_names_the_directories_to_protect(tmp_path):
    embedder = FakeEmbedder()
    snapshot = SnapshotSkillSource(write_snapshot(tmp_path / "snap.json", [], embedder), embedder)
    sink = BundleSink(tmp_path / "part", snapshot, git_sha="abc", peers=[tmp_path / "bundle"])
    run_id = sink.create_run({"hypothesis": "H", "arm": "baseline"})

    sink.finish_run(run_id, {"res": True, "blocked_attempts": 5, "blocked_processes": 7})

    assert _lines(tmp_path / "part" / "runs.jsonl")[-1]["blocked_attempts"] == 5
    assert _lines(tmp_path / "part" / "runs.jsonl")[-1]["blocked_processes"] == 7
    assert sink.protected_paths() == [tmp_path / "part", tmp_path / "bundle"]
