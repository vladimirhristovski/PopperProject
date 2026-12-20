MAX_FEEDBACK = 3
REVIEW_RETRIES = 3


class ReviewGate:
    def __init__(self, real_proposal_agent, reviewer, max_attempts=3, review_retries=REVIEW_RETRIES):
        self._real = real_proposal_agent
        self._reviewer = reviewer
        self._max_attempts = max_attempts
        self._review_retries = review_retries
        self._round = 0
        self._round_rejections = []
        self.rejected = []
        self.reviews = []
        self.review_failures = []
        self.review_errors = 0
        self.overrides = 0

    def __getattr__(self, name):
        if name == "_real":
            raise AttributeError(name)
        return getattr(self._real, name)

    @property
    def unreviewed(self):
        return len(self.review_failures)

    def _prior_designs(self):
        existing = getattr(self._real, "existing_tests", [])
        failed = getattr(self._real, "failed_tests", [])
        return list(existing) + list(failed)

    def _prompt_with_rejections(self, test_results):
        if not self._round_rejections:
            return test_results
        block = (
            "\n\nDesigns rejected by the reviewer for this proposal, each with the reviewer's feedback. "
            "Please revise your design to address the feedback; do not resubmit a rejected design unchanged:\n"
            + "\n".join(
                f"- Design: {design}\n  Reviewer feedback: {reason}"
                for design, reason in self._round_rejections[-MAX_FEEDBACK:]
            )
        )
        return (test_results or "") + block

    def _review(self, main_hypothesis, proposal, attempt, log):
        errors = []
        for _ in range(self._review_retries):
            try:
                return self._reviewer.review(
                    main_hypothesis, proposal, self._prior_designs(), data=getattr(self._real, "data", None)
                )
            except Exception as e:
                errors.append(repr(e))
                self.review_errors += 1
        self.review_failures.append({"round": self._round, "attempt": attempt, "proposal": proposal, "errors": errors})
        if log is not None:
            log.setdefault("reviewer_errors", []).append(
                f"Reviewer unavailable after {len(errors)} calls, design passed through unreviewed: "
                f"{errors[-1]}\nProposal:\n{proposal}"
            )
        return None

    def go(self, main_hypothesis, test_results=None, log=None):
        self._round += 1
        self._round_rejections = []
        proposal = None
        last_review = None
        for attempt in range(1, self._max_attempts + 1):
            mark_retry = getattr(self._real, "mark_retry", None)
            if attempt > 1 and mark_retry is not None:
                mark_retry()
            proposal = self._real.go(main_hypothesis, self._prompt_with_rejections(test_results), log)
            outcome = self._review(main_hypothesis, proposal, attempt, log)
            if outcome is None:
                return proposal
            approved, reasoning = outcome
            last_review = {
                "round": self._round,
                "attempt": attempt,
                "proposal": proposal,
                "approved": approved,
                "reason": reasoning,
                "overridden": False,
            }
            self.reviews.append(last_review)
            if log is not None:
                verdict = "approved" if approved else "rejected"
                log.setdefault("reviewer", []).append(
                    f"Reviewer verdict: {verdict}\nReasoning: {reasoning}\nProposal:\n{proposal}"
                )
            if approved:
                return proposal
            self.rejected.append(proposal)
            self._round_rejections.append((proposal, reasoning))
        if last_review is not None and not last_review["approved"]:
            last_review["overridden"] = True
            self.overrides += 1
        return proposal

    def add_to_existing_tests(self, test):
        self._real.add_to_existing_tests(test)

    def add_to_failed_tests(self, test):
        self._real.add_to_failed_tests(test)
