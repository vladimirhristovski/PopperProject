import pytest

from popper_upgrade.reviewer.gate import ReviewGate


class _FakeRealAgent:
    def __init__(self, proposals):
        self._proposals = iter(proposals)
        self.calls = []
        self.failed_tests = []
        self.existing_tests = []
        self.received_test_results = []

    def go(self, main_hypothesis, test_results=None, log=None):
        proposal = next(self._proposals)
        self.calls.append((main_hypothesis, test_results, log))
        self.received_test_results.append(test_results)
        if isinstance(proposal, Exception):
            raise proposal
        return proposal

    def add_to_existing_tests(self, test):
        self.existing_tests.append(test)

    def add_to_failed_tests(self, test):
        self.failed_tests.append(test)


class _FakeReviewer:
    def __init__(self, verdicts):
        self._verdicts = iter(verdicts)
        self.calls = []
        self.data = []

    def review(self, main_hypothesis, proposal, prior_designs, data=None):
        verdict = next(self._verdicts)
        self.calls.append((main_hypothesis, proposal, prior_designs))
        self.data.append(data)
        return verdict


def test_returns_immediately_on_first_approval():
    real = _FakeRealAgent(["proposal 1"])
    reviewer = _FakeReviewer([(True, "looks good")])
    gate = ReviewGate(real, reviewer, max_attempts=3)

    result = gate.go("hypothesis", "prior tests", log={})

    assert result == "proposal 1"
    assert len(real.calls) == 1
    assert real.failed_tests == []


def test_retries_on_rejection_then_returns_approved_proposal():
    real = _FakeRealAgent(["proposal 1", "proposal 2"])
    reviewer = _FakeReviewer([(False, "redundant"), (True, "approved now")])
    gate = ReviewGate(real, reviewer, max_attempts=3)

    result = gate.go("hypothesis", "prior tests", log={})

    assert result == "proposal 2"
    assert real.failed_tests == []
    assert gate.rejected == ["proposal 1"]
    assert len(real.calls) == 2


def test_returns_last_proposal_when_attempts_exhausted():
    real = _FakeRealAgent(["proposal 1", "proposal 2"])
    reviewer = _FakeReviewer([(False, "no"), (False, "still no")])
    gate = ReviewGate(real, reviewer, max_attempts=2)

    result = gate.go("hypothesis", "prior tests", log={})

    assert result == "proposal 2"
    assert real.failed_tests == []
    assert gate.rejected == ["proposal 1", "proposal 2"]


def test_logs_one_reviewer_entry_per_attempt():
    real = _FakeRealAgent(["proposal 1", "proposal 2"])
    reviewer = _FakeReviewer([(False, "no"), (True, "yes")])
    gate = ReviewGate(real, reviewer, max_attempts=3)
    log = {}

    gate.go("hypothesis", "prior tests", log=log)

    assert len(log["reviewer"]) == 2
    assert "rejected" in log["reviewer"][0]
    assert "approved" in log["reviewer"][1]


class _FlakyReviewer:
    def __init__(self, results):
        self._results = iter(results)
        self.calls = []

    def review(self, main_hypothesis, proposal, prior_designs, data=None):
        self.calls.append((main_hypothesis, proposal, prior_designs))
        result = next(self._results)
        if isinstance(result, Exception):
            raise result
        return result


def test_reviewer_exception_is_retried_without_counting_as_a_rejection():
    real = _FakeRealAgent(["proposal 1"])
    reviewer = _FlakyReviewer([ValueError("malformed JSON from model"), TimeoutError("slow"), (True, "approved now")])
    gate = ReviewGate(real, reviewer, max_attempts=3)
    log = {}

    result = gate.go("hypothesis", "prior tests", log=log)

    assert result == "proposal 1"
    assert len(real.calls) == 1
    assert len(reviewer.calls) == 3
    assert gate.rejected == []
    assert gate.review_errors == 2
    assert gate.unreviewed == 0
    assert [(r["approved"], r["reason"]) for r in gate.reviews] == [(True, "approved now")]
    assert "reviewer" in log and "reviewer_errors" not in log


def test_review_errors_are_never_fed_back_to_the_designer():
    real = _FakeRealAgent(["P1", "P2"])
    reviewer = _FlakyReviewer([ValueError("boom"), (False, "needs a control"), (True, "yes")])

    ReviewGate(real, reviewer, max_attempts=3).go("H", "base", {})

    second = real.received_test_results[1]
    assert "needs a control" in second
    assert "boom" not in second


def test_design_passes_through_unreviewed_when_every_review_call_fails():
    real = _FakeRealAgent(["proposal 1", "unused"])
    reviewer = _FlakyReviewer([ValueError("one"), ValueError("two"), ValueError("three")])
    gate = ReviewGate(real, reviewer, max_attempts=3)
    log = {}

    result = gate.go("hypothesis", "prior tests", log=log)

    assert result == "proposal 1"
    assert len(real.calls) == 1
    assert len(reviewer.calls) == 3
    assert gate.rejected == []
    assert gate.reviews == []
    assert gate.overrides == 0
    assert gate.review_errors == 3
    assert gate.unreviewed == 1
    [failure] = gate.review_failures
    assert (failure["round"], failure["attempt"], failure["proposal"]) == (1, 1, "proposal 1")
    assert len(failure["errors"]) == 3
    assert "three" in failure["errors"][-1]
    assert "unreviewed" in log["reviewer_errors"][0]
    assert "reviewer" not in log


def test_review_retry_count_is_configurable():
    real = _FakeRealAgent(["P1"])
    reviewer = _FlakyReviewer([ValueError("a"), ValueError("b"), (True, "ok")])
    gate = ReviewGate(real, reviewer, max_attempts=3, review_retries=2)

    gate.go("H", "base", {})

    assert len(reviewer.calls) == 2
    assert gate.unreviewed == 1


def test_proposal_generation_exception_propagates_without_retry():
    real = _FakeRealAgent([ValueError("malformed structured output"), "proposal 2"])
    reviewer = _FakeReviewer([(True, "approved")])
    gate = ReviewGate(real, reviewer, max_attempts=3)

    with pytest.raises(ValueError, match="malformed structured output"):
        gate.go("hypothesis", "prior tests", log={})

    assert len(real.calls) == 1
    assert reviewer.calls == []


def test_designer_exception_after_a_rejection_propagates():
    real = _FakeRealAgent(["P1", RuntimeError("designer down")])
    gate = ReviewGate(real, _FakeReviewer([(False, "no")]), max_attempts=3)

    with pytest.raises(RuntimeError, match="designer down"):
        gate.go("H", "base", {})


def test_reviewer_receives_the_agents_data_description():
    real = _FakeRealAgent(["P1"])
    real.data = "table df_x with columns a, b"
    reviewer = _FakeReviewer([(True, "ok")])

    ReviewGate(real, reviewer).go("H", "base", {})

    assert reviewer.data == ["table df_x with columns a, b"]


def test_feedback_is_reset_for_each_proposal_round():
    real = _FakeRealAgent(["P1", "P2", "P3", "P4"])
    reviewer = _FakeReviewer([(False, "reason one"), (True, "ok"), (True, "ok")])
    gate = ReviewGate(real, reviewer)

    gate.go("H", "base", {})
    gate.go("H", "base", {})

    assert "P1" in real.received_test_results[1]
    assert real.received_test_results[2] == "base"
    assert gate.rejected == ["P1"]


def test_feedback_is_capped_to_the_last_three_rejections():
    real = _FakeRealAgent([f"P{i}" for i in range(1, 7)])
    reviewer = _FakeReviewer([(False, f"reason {i}") for i in range(1, 6)] + [(True, "ok")])

    ReviewGate(real, reviewer, max_attempts=6).go("H", "base", {})

    last = real.received_test_results[5]
    assert "P1" not in last and "P2" not in last
    assert last.index("P3") < last.index("P4") < last.index("P5")
    assert "reason 2" not in last and "reason 5" in last


def test_retry_after_rejection_is_marked_on_the_wrapped_agent():
    class Marking(_FakeRealAgent):
        def __init__(self, proposals):
            super().__init__(proposals)
            self.marks = []

        def mark_retry(self):
            self.marks.append(len(self.calls))

    real = Marking(["P1", "P2", "P3"])

    ReviewGate(real, _FakeReviewer([(False, "no"), (False, "no"), (True, "ok")])).go("H", "base", {})

    assert real.marks == [1, 2]


def test_forwards_add_to_existing_and_failed_tests():
    real = _FakeRealAgent([])
    gate = ReviewGate(real, _FakeReviewer([]), max_attempts=3)

    gate.add_to_existing_tests("test A")
    gate.add_to_failed_tests("test B")

    assert real.existing_tests == ["test A"]
    assert real.failed_tests == ["test B"]


def test_gate_exposes_real_failed_tests():
    real = _FakeRealAgent([])

    assert ReviewGate(real, _FakeReviewer([])).failed_tests is real.failed_tests


def test_rejection_does_not_consume_popper_failed_tests():
    real = _FakeRealAgent(["P1", "P2"])
    gate = ReviewGate(real, _FakeReviewer([(False, "no"), (True, "yes")]))

    assert gate.go("H", "No Implemented Falsification Test Yet.", {}) == "P2"
    assert real.failed_tests == []
    assert gate.rejected == ["P1"]


def test_rejections_are_fed_back_with_the_reviewers_reason():
    real = _FakeRealAgent(["P1", "P2"])

    ReviewGate(real, _FakeReviewer([(False, "needs a control group"), (True, "yes")])).go("H", "base", {})

    assert real.received_test_results[0] == "base"
    second = real.received_test_results[1]
    assert second.startswith("base")
    assert "P1" in second
    assert "needs a control group" in second
    assert "revise" in second
    assert "unchanged" in second


def test_each_rejected_design_is_paired_with_its_own_reason():
    real = _FakeRealAgent(["P1", "P2", "P3"])
    reviewer = _FakeReviewer([(False, "reason one"), (False, "reason two"), (True, "yes")])

    ReviewGate(real, reviewer).go("H", "base", {})

    third = real.received_test_results[2]
    assert third.index("P1") < third.index("reason one") < third.index("P2") < third.index("reason two")


def test_reviewer_receives_only_existing_and_failed_designs_never_this_sessions_rejections():
    real = _FakeRealAgent(["P1", "P2", "P3"])
    real.existing_tests = ["E"]
    real.failed_tests = ["F"]
    reviewer = _FakeReviewer([(False, "no"), (False, "still no"), (True, "yes")])

    ReviewGate(real, reviewer).go("H", "base", {})

    assert [call[2] for call in reviewer.calls] == [["E", "F"]] * 3


def test_rejected_designs_stay_recorded_with_reasons_in_the_review_records():
    real = _FakeRealAgent(["P1", "P2"])
    gate = ReviewGate(real, _FakeReviewer([(False, "no"), (True, "yes")]))

    gate.go("H", "base", {})

    assert gate.rejected == ["P1"]
    records = [(r["proposal"], r["approved"], r["reason"]) for r in gate.reviews]
    assert records == [("P1", False, "no"), ("P2", True, "yes")]


def test_all_rejected_fails_open_and_counts_override():
    real = _FakeRealAgent(["P1", "P2", "P3"])
    gate = ReviewGate(real, _FakeReviewer([(False, "no")] * 3))

    assert gate.go("H", "base", {}) == "P3"
    assert gate.overrides == 1
    assert gate.reviews[-1]["overridden"] is True
    assert [r["attempt"] for r in gate.reviews] == [1, 2, 3]
    assert real.failed_tests == []


def test_review_round_increments_per_go():
    real = _FakeRealAgent(["P1", "P2"])
    gate = ReviewGate(real, _FakeReviewer([(True, "yes"), (True, "yes")]))

    gate.go("H", "base", {})
    gate.go("H", "base", {})

    assert [(r["round"], r["attempt"], r["approved"], r["overridden"]) for r in gate.reviews] == [
        (1, 1, True, False),
        (2, 1, True, False),
    ]
