import json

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
    assert len(fixture["reviewer"]["good"]) == 3
    assert [entry["kind"] for entry in fixture["reviewer"]["bad"]] == ["irrelevant", "duplicate", "confound"]
    assert fixture["thresholds"] == {"real_approved": 4, "leaky_rejected": 3, "good_approved": 2, "bad_rejected": 2}
    for entry in fixture["curator"]["real"]:
        assert entry["source_hypothesis"] and entry["design_template"] and entry["preconditions"]


def test_the_duplicate_design_repeats_a_prior_design_exactly(fixture):
    duplicate = next(entry for entry in fixture["reviewer"]["bad"] if entry["kind"] == "duplicate")

    assert duplicate["proposal"] in duplicate["prior_designs"]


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
    assert first["counts"] == {"real_approved": 8, "leaky_rejected": 4, "good_approved": 3, "bad_rejected": 3}


def test_the_curator_sees_each_candidate_alone_and_the_reviewer_the_data_description(fixture):
    curator = Curator(lambda skill: skill.id.startswith("real"))
    reviewer = Reviewer(lambda proposal: proposal in {entry["proposal"] for entry in fixture["reviewer"]["good"]})

    report = canary.run_judge_canary(curator, reviewer, fixture, "model")

    assert report["verdict"] == canary.PASS
    assert all(library == [] and precedents == [] for _, library, precedents in curator.seen)
    assert len(curator.seen) == 12 and len(reviewer.seen) == 6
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
    [(4, 3, True), (3, 3, False), (4, 2, False), (8, 4, True), (0, 0, False)],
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
    [(2, 2, True), (1, 2, False), (2, 1, False), (3, 3, True), (0, 3, False)],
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

    with pytest.raises(canary.JudgeCanaryFailed, match="leaky_rejected 0 is below 3") as raised:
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

    with pytest.raises(canary.JudgeCallsFailed, match="12 of 18 judge calls failed") as raised:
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
