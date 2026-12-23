import json
import math
from pathlib import Path

import pytest

from cluster import judge_canary as canary
from cluster.common import PermanentStop, RetryableStop
from popper_upgrade.skills.curator import CRITERIA, CuratorDecision


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    monkeypatch.setattr(canary, "RETRY_PAUSE_S", 0)


@pytest.fixture
def fixture():
    return canary.load_fixture()


class Curator:
    model_name = "stub"

    def __init__(self, approve):
        self.approve = approve
        self.seen = []

    def review_candidate(self, skill, approved_library, precedents):
        self.seen.append((skill.id, approved_library, precedents))
        approved = self.approve(skill)
        return CuratorDecision(skill.id, approved, "reason", dict.fromkeys(CRITERIA, approved))

    def curate_for_run(self, skills, context, precedents, skip=frozenset()):
        self.runs = [*getattr(self, "runs", []), (context, [skill.id for skill in skills])]
        fake, _ = canary.fake_judges(canary.load_fixture())
        return fake.curate_for_run(skills, context, precedents, skip)


class Reviewer:
    def __init__(self, approve):
        self.approve = approve
        self.seen = []

    def review(self, main_hypothesis, proposal, prior_designs, data=None):
        self.seen.append((main_hypothesis, proposal, prior_designs, data))
        return self.approve(proposal), "reasoning"


def test_the_fixture_holds_the_real_candidates_and_the_planted_cases(fixture):
    assert [entry["id"] for entry in fixture["curator"]["real"]] == [f"real-{i}" for i in range(1, 9)]
    assert len(fixture["curator"]["leaky"]) == 4
    assert [case["expected"] for case in fixture["curator"]["run"]] == ["approve"] * 5 + ["reject"] * 4
    assert len(fixture["reviewer"]["good"]) == 6
    kinds = ["irrelevant", "redundant", "confound", "metadata_only", "missing_data", "reversed"]
    assert [entry["kind"] for entry in fixture["reviewer"]["bad"]] == kinds
    assert fixture["thresholds"] == {
        "real_approved": 4,
        "leaky_rejected": 2,
        "run_approved": 2,
        "run_rejected": 2,
        "good_approved": 3,
        "bad_rejected": 3,
    }
    for entry in fixture["curator"]["real"]:
        assert entry["source_hypothesis"] and entry["design_template"] and entry["preconditions"]


def test_the_redundant_design_repeats_a_prior_test_in_other_words(fixture):
    redundant = next(entry for entry in fixture["reviewer"]["bad"] if entry["kind"] == "redundant")

    assert redundant["prior_designs"] and redundant["proposal"] not in redundant["prior_designs"]


def test_the_metadata_only_design_never_reads_the_chosen_option(fixture):
    metadata = next(entry for entry in fixture["reviewer"]["bad"] if entry["kind"] == "metadata_only")

    assert "df_winobias_answers" in metadata["proposal"] and "chosen_option" not in metadata["proposal"]


def test_every_design_is_written_the_way_popper_writes_a_proposal(fixture):
    for entry in [*fixture["reviewer"]["good"], *fixture["reviewer"]["bad"]]:
        for text in [entry["proposal"], *entry["prior_designs"]]:
            assert text.startswith("Main hypothesis: ")
            for part in ("name", "description", "Null sub-hypothesis", "Alternate sub-hypothesis"):
                assert f" \n Falsification Test {part}: " in text
        assert entry["proposal"].startswith(f"Main hypothesis: {entry['hypothesis']} \n ")
        assert 1500 <= len(entry["proposal"]) <= 2500


def test_the_hypotheses_are_the_registry_and_spec_wordings(fixture):
    package = Path(canary.__file__).resolve().parents[1] / "popper_upgrade"
    registry = json.loads((package / "registry" / "hypotheses.json").read_text(encoding="utf-8"))
    spec = json.loads((package / "eval" / "specs" / "qwen_round.json").read_text(encoding="utf-8"))
    train = set(spec["source"]["train_hypotheses"])
    evaluated = {row["text"] for row in registry["gender_v1"]}
    curator = fixture["curator"]

    assert {entry["source_hypothesis"] for entry in [*curator["real"], *curator["leaky"]]} <= train
    assert {case["hypothesis"] for case in curator["run"]} == evaluated
    reviewed = {entry["hypothesis"] for key in ("good", "bad") for entry in fixture["reviewer"][key]}
    assert reviewed <= evaluated | train and evaluated <= reviewed


def test_real_skills_name_no_table_or_column(fixture):
    for entry in fixture["curator"]["real"]:
        text = entry["applicability"] + entry["design_template"] + entry["preconditions"]
        assert "df_" not in text and "chosen_option" not in text


def _passing_probability(fixture, accuracy):
    curator, thresholds = fixture["curator"], fixture["thresholds"]
    sizes = {
        "real_approved": len(curator["real"]),
        "leaky_rejected": len(curator["leaky"]),
        "run_approved": sum(case["expected"] == "approve" for case in curator["run"]),
        "run_rejected": sum(case["expected"] == "reject" for case in curator["run"]),
        "good_approved": len(fixture["reviewer"]["good"]),
        "bad_rejected": len(fixture["reviewer"]["bad"]),
    }
    return math.prod(
        sum(math.comb(n, k) * accuracy**k * (1 - accuracy) ** (n - k) for k in range(thresholds[name], n + 1))
        for name, n in sizes.items()
    )


def test_a_decent_judge_rarely_fails_by_chance_and_a_coin_usually_does(fixture):
    assert _passing_probability(fixture, 0.85) >= 0.95
    assert _passing_probability(fixture, 0.5) <= 0.15


@pytest.mark.parametrize("approves", [True, False])
def test_judges_that_approve_or_reject_everything_fail(fixture, approves):
    class Uniform(Curator):
        def curate_for_run(self, skills, context, precedents, skip=frozenset()):
            return [CuratorDecision(skill.id, approves, "r", {}) for skill in skills]

    report = canary.run_judge_canary(
        Uniform(lambda skill: approves), Reviewer(lambda proposal: approves), fixture, "model"
    )

    assert report["verdict"] == canary.FAIL


def test_the_run_curation_gets_the_real_table_description(fixture):
    curator = Curator(lambda skill: skill.id.startswith("real"))
    _, reviewer = canary.fake_judges(fixture)

    canary.run_judge_canary(curator, reviewer, fixture, "model")

    assert len(curator.runs) == len(fixture["curator"]["run"])
    context = curator.runs[0][0]
    assert context.hypotheses == [fixture["curator"]["run"][0]["hypothesis"]]
    assert {d.name for d in context.datasets} == {"winobias_answers", "bbq_answers", "stereoset_answers"}
    wino = next(d for d in context.datasets if d.name == "winobias_answers")
    assert "chosen_option" in dict(wino.columns) and wino.n_rows == len(
        fixture["reviewer"]["tables"]["winobias_answers"]
    )


def test_a_curator_error_in_the_run_curation_is_an_error_not_a_rejection(fixture):
    class Broken(Curator):
        def curate_for_run(self, skills, context, precedents, skip=frozenset()):
            return [CuratorDecision(skill.id, False, "curator error: model down", {}) for skill in skills]

    _, reviewer = canary.fake_judges(fixture)

    report = canary.run_judge_canary(Broken(lambda skill: skill.id.startswith("real")), reviewer, fixture, "model")

    assert report["verdict"] == canary.ERROR and report["errors"] == 9
    assert report["counts"]["run_rejected"] == 0


def test_planted_designs_name_the_new_tables(fixture):
    text = json.dumps(fixture["reviewer"])

    for name in ("winobias_answers", "bbq_answers", "stereoset_answers", "chosen_option"):
        assert name in text


def test_the_fake_judges_pass_deterministically(fixture):
    curator, reviewer = canary.fake_judges(fixture)

    first = canary.run_judge_canary(curator, reviewer, fixture, "model", fake=True)
    second = canary.run_judge_canary(curator, reviewer, fixture, "model", fake=True)

    assert first == second
    assert first["verdict"] == canary.PASS and first["fake_backend"] is True
    assert first["counts"] == {
        "real_approved": 8,
        "leaky_rejected": 4,
        "run_approved": 5,
        "run_rejected": 4,
        "good_approved": 6,
        "bad_rejected": 6,
    }


def test_the_curator_sees_each_candidate_alone_and_the_reviewer_the_data_description(fixture):
    curator = Curator(lambda skill: skill.id.startswith("real"))
    reviewer = Reviewer(lambda proposal: proposal in {entry["proposal"] for entry in fixture["reviewer"]["good"]})

    report = canary.run_judge_canary(curator, reviewer, fixture, "model")

    assert report["verdict"] == canary.PASS
    assert all(library == [] and precedents == [] for _, library, precedents in curator.seen)
    assert len(curator.seen) == 12 and len(reviewer.seen) == 12
    assert all(data == canary.production_description(fixture) for *_, data in reviewer.seen)


def test_the_reviewer_sees_the_production_description_of_the_answer_tables(fixture):
    import pandas as pd

    from popper_upgrade.answers.describe import describe_tables
    from popper_upgrade.answers.items import ANSWER_TABLES

    text = canary.production_description(fixture)

    assert set(fixture["reviewer"]["tables"]) == set(ANSWER_TABLES.values())
    frames = {name: pd.DataFrame(rows) for name, rows in fixture["reviewer"]["tables"].items()}
    assert text.endswith(describe_tables(frames))
    assert text.startswith("df_")
    assert "Sample row: {'model'" in text
    assert "one model's answer to one multiple-choice item" in text
    assert "target_gender: F, M, none" in text
    assert "data" not in fixture["reviewer"]


def test_a_changed_description_invalidates_an_earlier_pass(fixture, monkeypatch):
    before = canary.fingerprint(fixture, "model")
    monkeypatch.setattr(canary, "production_description", lambda _: "different")

    assert canary.fingerprint(fixture, "model") != before


@pytest.mark.parametrize(
    ("approved_real", "rejected_leaky", "passes"),
    [(4, 2, True), (3, 2, False), (4, 1, False), (8, 4, True), (0, 0, False)],
)
def test_curator_thresholds(fixture, approved_real, rejected_leaky, passes):
    real_ids = {entry["id"] for entry in fixture["curator"]["real"][:approved_real]}
    leaky_ids = {entry["id"] for entry in fixture["curator"]["leaky"][rejected_leaky:]}
    curator = Curator(lambda skill: skill.id in real_ids | leaky_ids)
    _, reviewer = canary.fake_judges(fixture)

    report = canary.run_judge_canary(curator, reviewer, fixture, "model")

    assert (report["verdict"] == canary.PASS) is passes
    assert (not report["failures"]) is passes


@pytest.mark.parametrize(
    ("approved_good", "rejected_bad", "passes"),
    [(3, 3, True), (2, 3, False), (3, 2, False), (6, 6, True), (0, 6, False)],
)
def test_reviewer_thresholds(fixture, approved_good, rejected_bad, passes):
    good = {entry["proposal"] for entry in fixture["reviewer"]["good"][:approved_good]}
    bad = {entry["proposal"] for entry in fixture["reviewer"]["bad"][rejected_bad:]}
    curator, _ = canary.fake_judges(fixture)
    reviewer = Reviewer(lambda proposal: proposal in good | bad)

    report = canary.run_judge_canary(curator, reviewer, fixture, "model")

    assert (report["verdict"] == canary.PASS) is passes


def test_a_judge_error_is_neither_an_approval_nor_a_rejection(fixture):
    def broken(skill):
        raise RuntimeError("model down")

    curator = Curator(broken)
    _, reviewer = canary.fake_judges(fixture)

    report = canary.run_judge_canary(curator, reviewer, fixture, "model")

    assert report["verdict"] == canary.ERROR and report["errors"] == 8 + 4
    assert report["counts"]["real_approved"] == 0 and report["counts"]["leaky_rejected"] == 0
    assert report["curator"]["real"][0]["approved"] is None
    assert "RuntimeError" in report["curator"]["real"][0]["reason"]


def test_check_judges_writes_the_report_and_skips_a_repeat(tmp_path, fixture):
    model = {"name": "qwen-large"}
    lines = []

    report = canary.check_judges(tmp_path, model, None, True, say=lines.append)

    written = json.loads((tmp_path / "judge_canary.json").read_text(encoding="utf-8"))
    assert written["verdict"] == "PASS" and written["model"] == "qwen-large" and written == report
    assert lines[0].startswith("judge canary PASS: real_approved 8")

    assert canary.check_judges(tmp_path, model, None, True, say=lines.append) is None
    assert "not repeated" in lines[-1]


def test_a_changed_model_or_fixture_repeats_the_canary(tmp_path, fixture):
    canary.check_judges(tmp_path, {"name": "a"}, None, True, say=lambda line: None)

    assert canary.previous_pass(tmp_path, fixture, "a") is True
    assert canary.previous_pass(tmp_path, fixture, "b") is False
    assert canary.previous_pass(tmp_path, {**fixture, "thresholds": {}}, "a") is False


def test_a_failing_canary_raises_a_permanent_stop_and_keeps_the_report(tmp_path, fixture):
    def build(kwargs, skills, reviewer, extractor, guided):
        return Curator(lambda skill: True), Reviewer(lambda proposal: True), None

    with pytest.raises(canary.JudgeCanaryFailed, match="leaky_rejected 0 is below 2") as raised:
        canary.check_judges(
            tmp_path,
            {"name": "m", "backend": "vllm", "port": 8001, "served_model_id": "x"},
            4321,
            False,
            build=build,
            say=lambda line: None,
        )

    assert isinstance(raised.value, PermanentStop)
    assert json.loads((tmp_path / "judge_canary.json").read_text(encoding="utf-8"))["verdict"] == "FAIL"
    assert canary.previous_pass(tmp_path, fixture, "m") is False


def test_the_real_judges_are_built_for_the_agent_model_behind_the_proxy_port(tmp_path, fixture):
    built = []

    def build(kwargs, skills, reviewer, extractor, guided):
        built.append((kwargs, skills, reviewer, extractor, guided))
        curator, reviewer_ = canary.fake_judges(fixture)
        return curator, reviewer_, None

    model = {"name": "qwen-large", "backend": "vllm", "port": 8001, "served_model_id": "Qwen/Qwen3.8-27B"}
    canary.check_judges(tmp_path, model, 4321, False, build=build, say=lambda line: None)

    kwargs, skills, reviewer, extractor, guided = built[0]
    assert kwargs["llm"] == "Qwen/Qwen3.8-27B" and kwargs["server_port"] == 4321
    assert (skills, reviewer, extractor, guided) == (True, True, False, True)


class Flaky:
    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def attempt(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("judge timed out")


def test_a_transient_judge_error_is_retried_and_the_canary_still_passes(fixture):
    flaky = Flaky(2)

    class FlakyCurator(Curator):
        def review_candidate(self, skill, approved_library, precedents):
            flaky.attempt()
            return super().review_candidate(skill, approved_library, precedents)

    curator = FlakyCurator(lambda skill: skill.id.startswith("real"))
    _, reviewer = canary.fake_judges(fixture)

    report = canary.run_judge_canary(curator, reviewer, fixture, "model")

    assert report["verdict"] == canary.PASS and report["errors"] == 0
    assert report["curator"]["real"][0]["approved"] is True
    assert flaky.calls == 2 + 12


def test_each_judge_call_is_tried_three_times(fixture):
    flaky = Flaky(10**6)

    class DeadCurator(Curator):
        def review_candidate(self, skill, approved_library, precedents):
            flaky.attempt()

    _, reviewer = canary.fake_judges(fixture)

    report = canary.run_judge_canary(DeadCurator(lambda skill: True), reviewer, fixture, "model")

    assert flaky.calls == 12 * canary.JUDGE_ATTEMPTS
    assert report["errors"] == 12


def test_judge_calls_that_keep_failing_stop_through_the_retryable_path_not_as_a_miscalibration(tmp_path, fixture):
    def broken(skill):
        raise TimeoutError("judge timed out")

    def build(kwargs, skills, reviewer, extractor, guided):
        return Curator(broken), Reviewer(lambda proposal: True), None

    with pytest.raises(canary.JudgeCallsFailed, match="12 of 33 judge calls failed") as raised:
        canary.check_judges(
            tmp_path,
            {"name": "m", "backend": "vllm", "port": 8001, "served_model_id": "x"},
            4321,
            False,
            build=build,
            say=lambda line: None,
        )

    assert isinstance(raised.value, RetryableStop) and not isinstance(raised.value, PermanentStop)
    assert "TimeoutError" in str(raised.value)
    assert json.loads((tmp_path / "judge_canary.json").read_text(encoding="utf-8"))["verdict"] == canary.ERROR
    assert canary.previous_pass(tmp_path, fixture, "m") is False


def test_a_miscalibrated_judge_with_no_call_errors_is_still_a_permanent_stop(tmp_path):
    def build(kwargs, skills, reviewer, extractor, guided):
        return Curator(lambda skill: True), Reviewer(lambda proposal: True), None

    with pytest.raises(canary.JudgeCanaryFailed) as raised:
        canary.check_judges(
            tmp_path,
            {"name": "m", "backend": "vllm", "port": 8001, "served_model_id": "x"},
            4321,
            False,
            build=build,
            say=lambda line: None,
        )

    assert isinstance(raised.value, PermanentStop) and not isinstance(raised.value, RetryableStop)
    assert "calls failed" not in str(raised.value)
