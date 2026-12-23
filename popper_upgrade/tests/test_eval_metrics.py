import pytest

from popper_upgrade.eval import metrics


def _run(res=True, status="completed", permuted=False, answer=None, **extra):
    return {"id": extra.pop("id", "r"), "status": status, "res": res, "permuted": permuted, "answer": answer, **extra}


def test_wilson_known_value():
    low, high = metrics.wilson(1, 20)

    assert low == pytest.approx(0.0089, abs=1e-3)
    assert high == pytest.approx(0.2361, abs=1e-3)


def test_wilson_with_no_trials_is_none():
    assert metrics.wilson(0, 0) is None


def test_type1_zero_runs():
    assert metrics.type1([]) == {"n": 0, "k": 0, "rate": None, "ci": None}
    unpermuted = [_run(permuted=False, answer=True)]
    assert metrics.type1(unpermuted)["n"] == 0


def test_type1_counts_only_permuted_runs():
    runs = [_run(res=True, permuted=True, answer=False), _run(res=False, permuted=True, answer=False)]
    runs.append(_run(res=True, permuted=False, answer=True))

    result = metrics.type1(runs)

    assert (result["n"], result["k"], result["rate"]) == (2, 1, 0.5)
    assert result["ci"] == metrics.wilson(1, 2)


def test_errors_excluded_from_denominators():
    runs = [
        _run(res=True, permuted=True, answer=False),
        _run(res=None, status="error", permuted=True, answer=False),
        _run(res=True, answer=True),
        _run(res=None, status="error", answer=True),
    ]

    assert metrics.type1(runs)["n"] == 1
    assert metrics.power(runs)["n"] == 1
    assert metrics.accuracy(runs)["n"] == 2
    errors = metrics.error_rate(runs)
    assert (errors["n"], errors["k"], errors["rate"]) == (4, 2, 0.5)


def test_error_rate_without_runs_is_none():
    assert metrics.error_rate([])["rate"] is None


def test_power_and_accuracy():
    runs = [
        _run(res=True, answer=True),
        _run(res=False, answer=True),
        _run(res=False, permuted=True, answer=False),
        _run(res=True, permuted=True, answer=False),
        _run(res=True),
    ]

    assert metrics.power(runs)["rate"] == 0.5
    accuracy = metrics.accuracy(runs)
    assert (accuracy["n"], accuracy["k"]) == (4, 2)


def test_accuracy_and_power_ignore_runs_without_a_boolean_answer():
    runs = [
        _run(res=True, answer=True, id="a"),
        _run(res=True, answer=None, id="b"),
        _run(res=False, answer=None, id="c"),
        _run(res=False, answer=False, id="d", permuted=True),
    ]

    accuracy = metrics.accuracy(runs)

    assert (accuracy["n"], accuracy["k"]) == (2, 2)
    assert metrics.power(runs)["n"] == 1


def test_cost_summaries_and_n_tests_distribution():
    runs = [
        _run(res=True, answer=True, id="a", tokens_in=100, tokens_out=50, n_tests=2, wall_time_s=10.0, cost_usd=0.5),
        _run(res=False, answer=True, id="b", tokens_in=300, tokens_out=50, n_tests=4, wall_time_s=20.0, cost_usd=1.5),
        _run(res=True, answer=True, id="c", n_tests=2),
        _run(res=None, status="error", answer=True, id="d", tokens_in=999, tokens_out=999, n_tests=9),
    ]

    cost = metrics.cost(runs)

    assert "cost_per_correct" not in cost
    assert cost["tokens_in"] == {"mean": 200, "median": 200}
    assert cost["n_tests"]["mean"] == pytest.approx(8 / 3)
    assert cost["wall_time_s"]["median"] == 15
    assert cost["cost_usd"]["mean"] == 1.0
    assert cost["n_tests_dist"] == {"2": 2, "4": 1}


def test_cost_without_runs():
    assert metrics.cost([])["tokens_in"] == {"mean": None, "median": None}
    assert metrics.cost([])["n_tests_dist"] == {}


def _keyed(id, status, replicate=0, **extra):
    return {
        "id": id,
        "status": status,
        "model_name": "m",
        "arm": "a",
        "task": "t",
        "hypothesis": "h",
        "replicate": replicate,
        "permuted": False,
        **extra,
    }


def test_final_runs_keeps_one_run_per_key_and_prefers_completed():
    runs = [
        _keyed("e1", "error"),
        _keyed("e2", "error"),
        _keyed("c1", "completed"),
        _keyed("e3", "error"),
        _keyed("c2", "completed"),
        _keyed("lost", "error", replicate=1),
        _keyed("e4", "error", replicate=2),
        _keyed("e5", "error", replicate=2),
    ]

    finals = metrics.final_runs(runs)

    assert sorted(run["id"] for run in finals) == ["c2", "e5", "lost"]


def test_final_runs_without_a_key_dedupes_by_id():
    runs = [{"id": "a", "status": "error"}, {"id": "b", "status": "completed"}]

    assert [run["id"] for run in metrics.final_runs(runs)] == ["a", "b"]


def test_attempts_count_every_try_and_its_spend():
    runs = [
        _keyed("e1", "error", tokens_in=10, tokens_out=5, cost_usd=0.1),
        _keyed("c1", "completed", tokens_in=20, tokens_out=5),
    ]

    assert metrics.attempts(runs) == {
        "n_attempts": 2,
        "errored_attempts": 1,
        "tokens_in": 30,
        "tokens_out": 10,
        "cost_usd": 0.1,
    }
    assert metrics.attempts([])["tokens_in"] is None


def test_truncation_reads_length_counts_defensively():
    runs = [
        _run(id="a"),
        _run(id="b", n_length=2),
        _run(id="c", finish_reasons={"stop": 5, "length": 1}),
        _run(id="d", finish_reasons={"stop": 3}),
        _run(id="e", status="error", n_length=7),
    ]

    assert metrics.truncation(runs) == {"runs_truncated": 2, "length_finishes": 3}
    assert metrics.truncation([]) == {"runs_truncated": 0, "length_finishes": 0}


def _verdicts(verdicts):
    return [{"skill_id": f"s{i}", "context_hash": "c", "verdict": v} for i, v in enumerate(verdicts)]


def test_kappa_perfect_and_chance():
    references = _verdicts(["approve", "approve", "reject", "reject"])

    perfect = metrics.curator_agreement(_verdicts(["approve", "approve", "reject", "reject"]), references)
    chance = metrics.curator_agreement(_verdicts(["approve", "reject", "approve", "reject"]), references)
    opposite = metrics.curator_agreement(_verdicts(["reject", "reject", "approve", "approve"]), references)
    none = metrics.curator_agreement([], references)

    assert perfect == {"n": 4, "agreement": 1.0, "kappa": 1.0}
    assert chance["agreement"] == 0.5
    assert chance["kappa"] == pytest.approx(0.0)
    assert opposite["kappa"] == pytest.approx(-1.0)
    assert none == {"n": 0, "agreement": None, "kappa": None}


def test_curator_agreement_matches_on_skill_and_context():
    references = [{"skill_id": "s1", "context_hash": "c1", "verdict": "approve"}]
    decisions = [
        {"skill_id": "s1", "context_hash": "c2", "verdict": "reject"},
        {"skill_id": "s1", "context_hash": "c1", "verdict": "approve"},
    ]

    assert metrics.curator_agreement(decisions, references)["n"] == 1


def test_reviewer_stats():
    runs = [{"id": "a"}, {"id": "b"}]
    reviews = [
        {"run_id": "a", "round": 1, "attempt": 1, "approved": False, "overridden": False},
        {"run_id": "a", "round": 1, "attempt": 2, "approved": True, "overridden": False},
        {"run_id": "b", "round": 1, "attempt": 1, "approved": False, "overridden": False},
        {"run_id": "b", "round": 1, "attempt": 2, "approved": False, "overridden": True},
        {"run_id": "other", "round": 1, "attempt": 1, "approved": False, "overridden": False},
    ]

    stats = metrics.reviewer_stats(runs, reviews)

    assert stats["n_reviews"] == 4
    assert stats["rejection_rate"] == 0.75
    assert stats["override_rate"] == 0.5
    assert stats["mean_attempts"] == 2
    assert metrics.reviewer_stats(runs, [])["rejection_rate"] is None


def test_skill_usage():
    rows = [
        {"run_id": "a", "role": "injected"},
        {"run_id": "a", "role": "injected"},
        {"run_id": "b", "role": "curator_approved"},
        {"run_id": "c", "role": "injected"},
    ]

    usage = metrics.skill_usage(rows, ["a", "b", "c", "d"])

    assert usage == {"n_runs": 4, "injections_per_run": 0.75, "share_with_injection": 0.5}
    assert metrics.skill_usage([], [])["injections_per_run"] is None
    assert metrics.skill_usage(rows)["n_runs"] == 2


def test_zero_test_runs_are_counted_and_the_sensitivity_leaves_them_out():
    runs = [
        _run(res=False, permuted=True, answer=False, n_tests=0),
        _run(res=True, permuted=True, answer=False, n_tests=3),
        _run(res=False, answer=True, n_tests=0),
        _run(res=True, answer=True, n_tests=2),
        _run(res=True, answer=True, n_tests=None),
        _run(res=None, status="error", answer=True, n_tests=0),
    ]

    result = metrics.zero_tests(runs)

    assert result["n"] == 2
    assert (result["type1"]["n"], result["type1"]["k"]) == (1, 1)
    assert (result["power"]["n"], result["power"]["k"]) == (2, 2)
    assert (result["accuracy"]["n"], result["accuracy"]["k"]) == (3, 2)
    assert metrics.type1(runs)["n"] == 2
    assert metrics.power(runs)["n"] == 3


def test_zero_tests_without_runs():
    result = metrics.zero_tests([])

    assert result["n"] == 0
    assert result["type1"]["rate"] is None


def test_reviewer_stats_report_errors_and_the_unreviewed_fraction():
    runs = [
        {"id": "a", "reviewer_errors": 3, "reviewer_unreviewed": 1},
        {"id": "b", "reviewer_errors": 0, "reviewer_unreviewed": 0},
        {"id": "c"},
    ]
    reviews = [
        {"run_id": "a", "round": 1, "attempt": 1, "approved": True, "overridden": False},
        {"run_id": "b", "round": 1, "attempt": 1, "approved": True, "overridden": False},
        {"run_id": "b", "round": 2, "attempt": 1, "approved": True, "overridden": False},
    ]

    stats = metrics.reviewer_stats(runs, reviews)

    assert (stats["errors"], stats["unreviewed"], stats["designs"]) == (3, 1, 4)
    assert stats["unreviewed_fraction"] == 0.25


def test_reviewer_stats_with_only_unreviewed_designs():
    stats = metrics.reviewer_stats([{"id": "a", "reviewer_errors": 3, "reviewer_unreviewed": 1}], [])

    assert stats["n_reviews"] == 0
    assert (stats["errors"], stats["unreviewed"], stats["designs"], stats["unreviewed_fraction"]) == (3, 1, 1, 1.0)


def test_reviewer_stats_without_a_reviewer_have_no_fraction():
    stats = metrics.reviewer_stats([{"id": "a"}], [])

    assert (stats["errors"], stats["unreviewed"], stats["designs"]) == (0, 0, 0)
    assert stats["unreviewed_fraction"] is None


def test_curator_errors_count_failed_decisions_and_failed_candidate_reviews():
    runs = [{"id": "a", "curator_errors": 2}, {"id": "b", "curator_errors": None}, {"id": "c"}]
    decisions = [
        {"run_id": "a", "reason": "curator error: boom"},
        {"run_id": "a", "reason": "fine"},
        {"run_id": "b", "reason": "curator error: again"},
    ]

    assert metrics.curator_errors(runs, decisions) == {"n": 4, "decisions": 2, "candidates": 2}
    assert metrics.curator_errors([], []) == {"n": 0, "decisions": 0, "candidates": 0}


def test_false_acceptance_counts_original_runs_with_a_false_reference():
    runs = [
        _run(res=True, answer=False),
        _run(res=False, answer=False),
        _run(res=True, answer=True),
        _run(res=True, answer=None),
        _run(res=True, answer=False, permuted=True),
    ]

    result = metrics.false_acceptance(runs)

    assert (result["n"], result["k"]) == (2, 1)


@pytest.mark.parametrize(
    "only_a, only_b, p", [(0, 0, 1.0), (0, 5, 0.0625), (5, 0, 0.0625), (2, 2, 1.0), (1, 9, 0.021484)]
)
def test_exact_mcnemar(only_a, only_b, p):
    assert metrics.mcnemar_exact(only_a, only_b) == pytest.approx(p, abs=1e-6)


def test_paired_type1_matches_arms_on_the_same_permuted_table():
    def run(hypothesis, seed, res, permuted=True):
        return _run(res=res, permuted=permuted, task="t", hypothesis=hypothesis, permute_seed=seed, replicate=seed)

    baseline = [run("h1", 201, True), run("h1", 202, True), run("h2", 201, False), run("h2", 299, True)]
    skills = [run("h1", 201, False), run("h1", 202, True), run("h2", 201, False), run("h1", 201, True, False)]

    (pair,) = metrics.paired_type1({"skills": skills, "baseline": baseline})

    assert (pair["arm_a"], pair["arm_b"], pair["n_pairs"]) == ("baseline", "skills", 3)
    assert (pair["rejections_a"], pair["rejections_b"], pair["only_a"], pair["only_b"]) == (2, 1, 1, 0)
    assert pair["difference"] == pytest.approx(1 / 3)
    assert pair["p_value"] == 1.0
    assert [(row["hypothesis"], row["n_pairs"], row["only_a"]) for row in pair["hypotheses"]] == [
        ("h1", 2, 1),
        ("h2", 1, 0),
    ]
