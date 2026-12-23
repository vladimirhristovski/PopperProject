import csv
import hashlib
import json

import pytest

from popper_upgrade.eval.report import (
    render_markdown,
    report_from_bundle,
    report_from_parts,
    write_report,
)

LEARN_ID = "learn"
EVAL_ID = "eval"


def _write(directory, name, rows):
    (directory / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _run(index, status, replicate=0, answer=True, res=True, permuted=False, experiment_id=EVAL_ID, **extra):
    return {
        "id": f"r{index}",
        "experiment_id": experiment_id,
        "status": status,
        "model_name": "m",
        "arm": "baseline",
        "task": "t",
        "hypothesis": "h",
        "replicate": replicate,
        "permuted": permuted,
        "answer": answer,
        "created_at": f"2026-12-01T00:00:{index:02d}",
        **({"res": res} if status == "completed" else {}),
        **extra,
    }


@pytest.fixture
def bundle(tmp_path):
    experiments = [
        {"id": LEARN_ID, "name": "x", "status": "closed", "spec": {"phase": "learn", "planned_runs": {"skills": 2}}},
        {"id": EVAL_ID, "name": "x", "status": "open", "spec": {"planned_runs": {"baseline": 3}}},
    ]
    runs = [
        _run(1, "error", tokens_in=100, tokens_out=10, cost_usd=0.2),
        _run(2, "error", tokens_in=100, tokens_out=10, cost_usd=0.2),
        _run(3, "completed", tokens_in=200, tokens_out=20, cost_usd=0.4, n_tests=2, n_length=1),
        _run(4, "error", replicate=1, tokens_in=50, tokens_out=5, cost_usd=0.1),
        _run(5, "completed", replicate=2, answer=None, res=True, permuted=False, tokens_in=10, tokens_out=1, n_tests=3),
        _run(6, "completed", replicate=3, answer=False, res=True, permuted=True, tokens_in=10, tokens_out=1, n_tests=3),
        _run(7, "completed", experiment_id=LEARN_ID, tokens_in=1000, tokens_out=100, cost_usd=1.5),
        _run(8, "error", experiment_id=LEARN_ID, tokens_in=500, tokens_out=50, cost_usd=0.5),
    ]
    directory = tmp_path / "bundle"
    directory.mkdir()
    _write(directory, "experiments.jsonl", experiments)
    _write(directory, "runs.jsonl", runs)
    return directory


def test_report_deduplicates_retries_and_exposes_attempts(bundle):
    report = report_from_bundle(bundle)

    row = report["rows"][0]
    assert row["attempts"] == {
        "n_attempts": 6,
        "errored_attempts": 3,
        "tokens_in": 470,
        "tokens_out": 47,
        "cost_usd": pytest.approx(0.9),
    }
    assert (row["n_runs"], row["n_completed"]) == (4, 3)
    assert row["completeness"] == 1
    assert (row["error_rate"]["k"], row["error_rate"]["n"]) == (3, 6)
    assert (row["accuracy"]["n"], row["accuracy"]["k"]) == (2, 1)
    assert (row["type1"]["n"], row["type1"]["k"]) == (1, 1)
    assert row["power"]["n"] == 1
    assert row["cost"]["n_tests_dist"] == {"2": 1, "3": 2}
    assert row["truncation"] == {"runs_truncated": 1, "length_finishes": 1}
    assert "cost_per_correct" not in row["cost"]


def test_report_includes_learning_phase_spend(bundle):
    learning = report_from_bundle(bundle)["learning"]

    assert (learning["tokens_in"], learning["tokens_out"], learning["cost_usd"]) == (1500, 150, 2.0)
    assert "learning spend: 1500 tokens in, 150 tokens out, cost USD 2.00" in render_markdown(
        report_from_bundle(bundle)
    )


def test_markdown_and_csv_show_attempts_truncation_and_no_cost_per_correct(bundle, tmp_path):
    report = report_from_bundle(bundle)

    write_report(report, tmp_path / "out")

    markdown = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "failed attempts" in markdown
    assert "truncated runs" in markdown
    assert "tests distribution" in markdown
    assert "2: 1, 3: 2" in markdown
    assert "per correct" not in markdown
    with (tmp_path / "out" / "summary.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert table[0]["attempts_n_attempts"] == "6"
    assert table[0]["attempts_errored_attempts"] == "3"
    assert json.loads(table[0]["cost_n_tests_dist"]) == {"2": 1, "3": 2}
    assert table[0]["truncation_runs_truncated"] == "1"
    assert "cost_cost_per_correct" not in table[0]


def _sensitivity_bundle(tmp_path):
    experiments = [{"id": EVAL_ID, "name": "x", "status": "open", "spec": {"planned_runs": {"baseline": 6}}}]
    runs = [
        _run(1, "completed", replicate=0, answer=True, res=False, n_tests=0, reviewer_errors=3, reviewer_unreviewed=1),
        _run(2, "completed", replicate=1, answer=True, res=True, n_tests=2, reviewer_errors=0, reviewer_unreviewed=0),
        _run(3, "completed", replicate=2, answer=False, res=False, permuted=True, n_tests=0, curator_errors=2),
        _run(4, "completed", replicate=3, answer=False, res=True, permuted=True, n_tests=3, curator_errors=0),
    ]
    reviews = [
        {"id": "x1", "run_id": "r2", "round": 1, "attempt": 1, "approved": True, "overridden": False},
        {"id": "x2", "run_id": "r2", "round": 2, "attempt": 1, "approved": True, "overridden": False},
        {"id": "x3", "run_id": "r1", "round": 1, "attempt": 1, "approved": True, "overridden": False},
    ]
    decision = {"skill_id": "s", "trigger": "pre_run", "decider": "curator"}
    decisions = [
        {**decision, "run_id": "r1", "verdict": "reject", "reason": "curator error: boom"},
        {**decision, "run_id": "r2", "verdict": "approve", "reason": "fine"},
    ]
    directory = tmp_path / "sensitivity"
    directory.mkdir()
    _write(directory, "experiments.jsonl", experiments)
    _write(directory, "runs.jsonl", runs)
    _write(directory, "design_reviews.jsonl", reviews)
    _write(directory, "skill_decisions.jsonl", decisions)
    return directory


def test_report_counts_zero_test_runs_and_keeps_the_primary_metrics_unchanged(tmp_path):
    row = report_from_bundle(_sensitivity_bundle(tmp_path))["rows"][0]

    assert (row["power"]["n"], row["power"]["k"]) == (2, 1)
    assert (row["type1"]["n"], row["type1"]["k"]) == (2, 1)
    zero = row["zero_tests"]
    assert zero["n"] == 2
    assert (zero["power"]["n"], zero["power"]["k"]) == (1, 1)
    assert (zero["type1"]["n"], zero["type1"]["k"]) == (1, 1)
    assert (zero["accuracy"]["n"], zero["accuracy"]["k"]) == (2, 1)


def test_report_shows_reviewer_outage_and_curator_errors_per_arm(tmp_path):
    row = report_from_bundle(_sensitivity_bundle(tmp_path))["rows"][0]

    assert row["reviewer"]["errors"] == 3
    assert (row["reviewer"]["unreviewed"], row["reviewer"]["designs"]) == (1, 4)
    assert row["reviewer"]["unreviewed_fraction"] == 0.25
    assert row["curator_errors"] == {"n": 3, "decisions": 1, "candidates": 2}


def test_markdown_and_csv_carry_the_sensitivity_and_error_columns(tmp_path):
    report = report_from_bundle(_sensitivity_bundle(tmp_path))

    write_report(report, tmp_path / "out")

    markdown = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "zero-test runs" in markdown
    assert "Type-I excl. zero-test" in markdown
    assert "unreviewed share" in markdown
    assert "reviewer errors" in markdown
    assert "curator errors" in markdown
    with (tmp_path / "out" / "summary.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert table[0]["zero_tests_n"] == "2"
    assert table[0]["zero_tests_power_k"] == "1"
    assert table[0]["reviewer_unreviewed_fraction"] == "0.25"
    assert table[0]["curator_errors_n"] == "3"


def _blinding_bundle(tmp_path, answers):
    experiments = [{"id": EVAL_ID, "name": "x", "status": "open", "spec": {"planned_runs": {"baseline": 4}}}]
    runs = [
        {**_run(1, "completed", replicate=0, hypothesis="h1"), "answer": answers[0], "blocked_attempts": 3},
        {
            **_run(2, "completed", replicate=0, hypothesis="h2"),
            "answer": answers[1],
            "blocked_attempts": 0,
            "blocked_processes": 4,
        },
        {
            **_run(3, "error", replicate=1, hypothesis="h2"),
            "answer": answers[1],
            "blocked_attempts": 2,
            "blocked_processes": 1,
        },
        {**_run(4, "completed", replicate=0, hypothesis="h1", permuted=True), "answer": False, "blocked_attempts": 1},
        {**_run(5, "completed", replicate=0, hypothesis="h3"), "answer": None},
    ]
    runs[2]["hypothesis"] = "h2"
    directory = tmp_path / "blinding"
    directory.mkdir()
    _write(directory, "experiments.jsonl", experiments)
    _write(directory, "runs.jsonl", runs)
    return directory


def test_report_counts_refused_file_accesses_and_program_starts_per_arm(tmp_path):
    report = report_from_bundle(_blinding_bundle(tmp_path, [True, False]))

    assert report["rows"][0]["blinding"] == {
        "n_runs": 5,
        "runs_blocked": 3,
        "blocked_attempts": 6,
        "runs_blocked_processes": 2,
        "blocked_processes": 5,
    }
    write_report(report, tmp_path / "out")
    markdown = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "## Blinding" in markdown
    assert (
        "| model | arm | runs | runs with a refused file access | refused file accesses "
        "| runs with a refused program start | refused program starts |"
    ) in markdown
    assert "| m | baseline | 5 | 3 | 6 | 2 | 5 |" in markdown
    with (tmp_path / "out" / "summary.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert table[0]["blinding_blocked_attempts"] == "6"
    assert table[0]["blinding_runs_blocked"] == "3"
    assert table[0]["blinding_blocked_processes"] == "5"
    assert table[0]["blinding_runs_blocked_processes"] == "2"


def test_report_lists_the_reference_verdict_of_every_hypothesis_and_does_not_warn_when_one_is_true(tmp_path):
    report = report_from_bundle(_blinding_bundle(tmp_path, [True, False]))

    assert report["reference"] == [
        {"task": "t", "hypothesis": "h1", "verdict": True},
        {"task": "t", "hypothesis": "h2", "verdict": False},
        {"task": "t", "hypothesis": "h3", "verdict": None},
    ]
    assert report["warnings"] == []
    write_report(report, tmp_path / "out")
    markdown = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "## Reference verdicts" in markdown
    assert "| t | h1 | True |" in markdown
    assert "| t | h2 | False |" in markdown
    assert "| t | h3 | undetermined |" in markdown
    assert "WARNING" not in markdown


def test_report_warns_that_power_is_undefined_when_no_hypothesis_has_a_true_reference(tmp_path):
    report = report_from_bundle(_blinding_bundle(tmp_path, [False, None]))

    assert report["rows"][0]["power"]["n"] == 0
    assert len(report["warnings"]) == 1
    write_report(report, tmp_path / "out")
    markdown = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "> **WARNING:** no hypothesis has reference verdict True, so power is undefined" in markdown
    assert markdown.index("WARNING") < markdown.index("## Outcomes")


def _trajectory(p, reply):
    log = {"executor": [f"```\n{reply}\n```", "NO CODE TEST FAILURES - FINISH", f"P-value: {p}"]}
    return json.dumps({"log": log, "tracked_stat": [p]})


def _flag_bundle(tmp_path):
    experiments = [{"id": EVAL_ID, "name": "x", "status": "open", "spec": {"planned_runs": {"baseline": 5}}}]
    runs = [
        _run(1, "completed", replicate=0, answer=False, res=True, permuted=True),
        _run(2, "completed", replicate=1, answer=False, res=False, permuted=True),
        _run(3, "completed", replicate=2, answer=False, res=True),
        _run(4, "completed", replicate=3, answer=False, res=True, permuted=True),
        _run(5, "completed", replicate=4, answer=False, res=True, permuted=True),
    ]
    directory = tmp_path / "flags"
    (directory / "trajectories").mkdir(parents=True)
    _write(directory, "experiments.jsonl", experiments)
    _write(directory, "runs.jsonl", runs)
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    invented = "Action: python_repl_ast\nAction Input: f()\nFinal Answer: p = 1e-37"
    impossible = "Final Answer: the test cannot be performed. p = 1.00e+00"
    (directory / "trajectories" / "r1.json").write_text(_trajectory(1e-37, invented), encoding="utf-8")
    (directory / "trajectories" / "r2.json").write_text(_trajectory(1.0, impossible), encoding="utf-8")
    (directory / "trajectories" / "r3.json").write_text(_trajectory(1e-37, invented), encoding="utf-8")
    (directory / "trajectories" / "r4.json").write_text("{not json", encoding="utf-8")
    return directory


@pytest.mark.parametrize("build", [report_from_bundle, lambda directory: report_from_parts([str(directory)])])
def test_report_counts_trajectory_flags_and_leaves_flagged_runs_out_in_the_sensitivity(tmp_path, build):
    row = build(_flag_bundle(tmp_path))["rows"][0]

    assert (row["flags"]["audited"], row["flags"]["unknown"]) == (3, 2)
    assert row["flags"]["unseen_p"] == {"runs": 2, "tests": 2}
    assert row["flags"]["unrun_final"] == {"runs": 2, "tests": 2}
    assert row["flags"]["gave_up"] == {"runs": 1, "tests": 1}
    assert row["flags"]["overflow"] == {"runs": 0, "tests": 0}
    assert (row["type1"]["k"], row["type1"]["n"]) == (3, 4)
    assert row["unseen_verdicts"]["n"] == 2
    assert (row["unseen_verdicts"]["type1"]["k"], row["unseen_verdicts"]["type1"]["n"]) == (2, 3)
    assert row["all_gave_up"]["n"] == 1
    assert (row["all_gave_up"]["type1"]["k"], row["all_gave_up"]["type1"]["n"]) == (3, 3)
    assert (row["false_acceptance"]["k"], row["false_acceptance"]["n"]) == (1, 1)


def test_markdown_and_csv_show_flags_false_acceptance_and_the_interval_note(tmp_path):
    report = report_from_bundle(_flag_bundle(tmp_path))

    write_report(report, tmp_path / "out")

    markdown = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "false acceptance (original, reference False)" in markdown
    assert "## Trajectory flags" in markdown
    assert "| m | baseline | 3 | 2 | 2 (2) | 2 (2) | 1 (1) | 3 (3) | 0 (0) |" in markdown
    assert "## Sensitivity excluding verdicts that depend on an unseen p-value" in markdown
    assert "## Sensitivity excluding runs where every test gave up" in markdown
    with (tmp_path / "out" / "summary.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert table[0]["flags_unknown"] == "2"
    assert table[0]["unseen_verdicts_n"] == "2"


def test_report_compares_arms_on_the_same_permuted_tables(tmp_path):
    experiments = [{"id": EVAL_ID, "name": "x", "status": "open", "spec": {}}]
    runs = [
        _run(index + offset, "completed", replicate=index, answer=False, res=res, permuted=True, permute_seed=index,
             arm=arm)
        for arm, offset, verdicts in (("baseline", 0, [True] * 5), ("skills", 5, [False] * 5))
        for index, res in enumerate(verdicts)
    ]
    directory = tmp_path / "paired"
    directory.mkdir()
    _write(directory, "experiments.jsonl", experiments)
    _write(directory, "runs.jsonl", runs)

    report = report_from_bundle(directory)

    (pair,) = report["paired"]
    assert (pair["model"], pair["only_a"], pair["only_b"], pair["difference"]) == ("m", 5, 0, 1.0)
    assert pair["p_value"] == 0.0625
    markdown = render_markdown(report)
    assert "| m | baseline | skills | 5 | 5/5 | 0/5 | +1.000 | 5 | 0 | 0.0625 |" in markdown
    assert "treat runs as independent" in markdown


@pytest.mark.parametrize("order", [1, -1])
def test_report_warns_about_mixed_experiments_data_and_libraries(tmp_path, order):
    experiments = [
        {"id": "e1", "name": "x", "status": "open", "spec": {"data_sha256": "aaa"}},
        {"id": "e2", "name": "x", "status": "open", "spec": {"data_sha256": "bbb"}},
    ]
    runs = [
        _run(1, "completed", experiment_id="e1", library_snapshot_id="s1"),
        _run(2, "completed", experiment_id="e2", library_snapshot_id="s2"),
        _run(3, "completed", experiment_id="e2", library_snapshot_id="s2", replicate=1),
    ]
    directory = tmp_path / "mixed"
    directory.mkdir()
    _write(directory, "experiments.jsonl", experiments[::order])
    _write(directory, "runs.jsonl", runs)

    report = report_from_bundle(directory)

    assert report["experiment"]["id"] == "e2"
    text = render_markdown(report)
    assert "more than one experiment: e1, e2; only e2 (2 attempts) is reported" in text
    assert "more than one data hash: aaa, bbb" in text
    assert "more than one library snapshot: s1, s2" in text


def test_gate_decisions_count_once_per_hypothesis_in_the_skill_arms(tmp_path):
    experiments = [{"id": EVAL_ID, "name": "x", "status": "open", "spec": {}}]
    runs = [_run(1, "completed"), _run(2, "completed", arm="skills"), _run(3, "completed", replicate=1, arm="skills")]
    gate = {"experiment_id": EVAL_ID, "hypothesis": "h", "trigger": "pre_run", "decider": "curator"}
    decisions = [
        {**gate, "skill_id": "s", "verdict": "reject", "reason": "curator error: boom"},
        {**gate, "skill_id": "s", "verdict": "approve", "reason": "fine"},
        {**gate, "skill_id": "t", "verdict": "reject", "reason": "curator error: boom"},
        {**gate, "skill_id": "u", "verdict": "approve", "reason": "fine", "experiment_id": "other"},
    ]
    _write(tmp_path, "experiments.jsonl", experiments)
    _write(tmp_path, "runs.jsonl", runs)
    _write(tmp_path, "skill_decisions.jsonl", decisions)
    context = hashlib.sha256(b"h").hexdigest()
    references = [{"skill_id": key, "context_hash": context, "verdict": "approve"} for key in "stu"]

    rows = {row["arm"]: row for row in report_from_bundle(tmp_path, references=references)["rows"]}

    assert (rows["skills"]["curator"]["n"], rows["skills"]["curator"]["agreement"]) == (2, 0.5)
    assert rows["skills"]["curator_errors"] == {"n": 1, "decisions": 1, "candidates": 0}
    assert rows["baseline"]["curator"]["n"] == 0
    assert rows["baseline"]["curator_errors"]["n"] == 0
