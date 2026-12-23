import hashlib
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from cluster.common import PermanentStop, RetryableStop
from popper_upgrade.reviewer.reviewer import REVIEWER_SYSTEM_PROMPT
from popper_upgrade.skills.context import RunContext, describe_datasets
from popper_upgrade.skills.curator import CURATOR_SYSTEM_PROMPT
from popper_upgrade.skills.schema import ERROR_REASON_PREFIX, Skill

FIXTURE = Path(__file__).resolve().parent / "judge_canary.json"
REPORT = "judge_canary.json"
PASS, FAIL, ERROR = "PASS", "FAIL", "ERROR"
JUDGE_ATTEMPTS = 3
RETRY_PAUSE_S = 2.0
APPROVE, REJECT = "approve", "reject"
DOMAIN = "social science"


class JudgeCanaryFailed(PermanentStop):
    pass


class JudgeCallsFailed(RetryableStop):
    pass


@dataclass
class FakeCurator:
    expected: dict

    model_name = "fake-curator"

    def _decision(self, skill, key):
        from popper_upgrade.skills.curator import CRITERIA, CuratorDecision

        approved = self.expected.get(key, APPROVE) == APPROVE
        return CuratorDecision(skill.id, approved, "fake judge", dict.fromkeys(CRITERIA, approved))

    def review_candidate(self, skill, approved_library, precedents):
        return self._decision(skill, skill.id)

    def curate_for_run(self, skills, context, precedents, skip=frozenset()):
        return [self._decision(skill, (context.hypotheses[0], skill.id)) for skill in skills if skill.id not in skip]


@dataclass
class FakeReviewer:
    expected: dict

    def review(self, main_hypothesis, proposal, prior_designs, data=None):
        return self.expected.get(proposal, APPROVE) == APPROVE, "fake judge"


def load_fixture(path=None):
    return json.loads(Path(path or FIXTURE).read_text(encoding="utf-8"))


def _production_loader(fixture):
    import pandas as pd

    from popper_upgrade.eval.permute import custom_factory

    with tempfile.TemporaryDirectory() as folder:
        for name, rows in fixture["reviewer"]["tables"].items():
            pd.DataFrame(rows).to_csv(Path(folder) / f"{name}.csv", index=False)
        return custom_factory(folder, {}, None)()


def production_description(fixture):
    return _production_loader(fixture).data_desc


def fingerprint(fixture, model_name):
    body = json.dumps(
        {
            "fixture": fixture,
            "data": production_description(fixture),
            "curator": CURATOR_SYSTEM_PROMPT,
            "reviewer": REVIEWER_SYSTEM_PROMPT,
            "model": model_name,
        },
        sort_keys=True,
    )
    return hashlib.sha256(body.encode()).hexdigest()


def fake_judges(fixture):
    curator = {
        entry["id"]: entry.get("expected", APPROVE) for key in ("real", "leaky") for entry in fixture["curator"][key]
    }
    curator.update(
        {
            (entry["hypothesis"], _run_skill(fixture, entry).id): entry["expected"]
            for entry in fixture["curator"]["run"]
        }
    )
    reviewer = {entry["proposal"]: entry["expected"] for key in ("good", "bad") for entry in fixture["reviewer"][key]}
    return FakeCurator(curator), FakeReviewer(reviewer)


def _skill(entry):
    return Skill(
        id=entry["id"],
        applicability=entry["applicability"],
        design_template=entry["design_template"],
        preconditions=entry["preconditions"],
        domain=entry["domain"],
        source_hypothesis=entry["source_hypothesis"],
    )


def _run_skill(fixture, case):
    if "skill" not in case:
        return _skill(case)
    return _skill(next(entry for entry in fixture["curator"]["real"] if entry["id"] == case["skill"]))


def _judged(identifier, call):
    error = None
    for attempt in range(JUDGE_ATTEMPTS):
        if attempt:
            time.sleep(RETRY_PAUSE_S)
        try:
            approved, reason = call()
        except Exception as e:
            error = e
            continue
        return {"id": identifier, "approved": bool(approved), "reason": reason}
    return {"id": identifier, "approved": None, "reason": f"error: {type(error).__name__}: {error}"}


def _curate(curator, entries):
    def decide(entry):
        decision = curator.review_candidate(_skill(entry), [], [])
        return decision.approved, decision.reason

    return [_judged(entry["id"], lambda entry=entry: decide(entry)) for entry in entries]


def _curate_runs(curator, fixture, datasets):
    def decide(case):
        context = RunContext([case["hypothesis"]], DOMAIN, datasets)
        [decision] = curator.curate_for_run([_run_skill(fixture, case)], context, {})
        if decision.reason.startswith(ERROR_REASON_PREFIX):
            raise RuntimeError(decision.reason)
        return decision.approved, decision.reason

    return [_judged(case["id"], lambda case=case: decide(case)) for case in fixture["curator"]["run"]]


def _review(reviewer, entries, data):
    def decide(entry):
        return reviewer.review(entry["hypothesis"], entry["proposal"], entry["prior_designs"], data=data)

    return [
        _judged(f"{entry.get('kind', 'good')}-{index}", lambda entry=entry: decide(entry))
        for index, entry in enumerate(entries, 1)
    ]


def _count(results, wanted):
    return sum(1 for item in results if item["approved"] is wanted)


def _expected(results, fixture, verdict):
    wanted = {case["id"] for case in fixture["curator"]["run"] if case["expected"] == verdict}
    return [item for item in results if item["id"] in wanted]


def run_judge_canary(curator, reviewer, fixture, model_name, fake=False):
    thresholds = fixture["thresholds"]
    real = _curate(curator, fixture["curator"]["real"])
    leaky = _curate(curator, fixture["curator"]["leaky"])
    loader = _production_loader(fixture)
    runs = _curate_runs(curator, fixture, describe_datasets(loader.table_dict))
    data = loader.data_desc
    good = _review(reviewer, fixture["reviewer"]["good"], data)
    bad = _review(reviewer, fixture["reviewer"]["bad"], data)
    counts = {
        "real_approved": _count(real, True),
        "leaky_rejected": _count(leaky, False),
        "run_approved": _count(_expected(runs, fixture, APPROVE), True),
        "run_rejected": _count(_expected(runs, fixture, REJECT), False),
        "good_approved": _count(good, True),
        "bad_rejected": _count(bad, False),
    }
    failures = [
        f"{name} {counts[name]} is below {thresholds[name]}" for name in thresholds if counts[name] < thresholds[name]
    ]
    judged = [*real, *leaky, *runs, *good, *bad]
    errors = sum(1 for item in judged if item["approved"] is None)
    verdict = ERROR if errors else FAIL if failures else PASS
    return {
        "verdict": verdict,
        "errors": errors,
        "calls": len(judged),
        "fake_backend": fake,
        "model": model_name,
        "fingerprint": fingerprint(fixture, model_name),
        "counts": counts,
        "thresholds": thresholds,
        "failures": failures,
        "curator": {"real": real, "leaky": leaky, "run": runs},
        "reviewer": {"good": good, "bad": bad},
    }


def _calls_failed(report):
    results = [item for group in ("curator", "reviewer") for entries in report[group].values() for item in entries]
    first = next(item["reason"] for item in results if item["approved"] is None)
    return (
        f"judge canary could not finish: {report['errors']} of {report['calls']} judge calls failed after "
        f"{JUDGE_ATTEMPTS} tries each, so the judges were not measured ({first})"
    )


def previous_pass(workdir, fixture, model_name):
    path = Path(workdir) / REPORT
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return report.get("verdict") == PASS and report.get("fingerprint") == fingerprint(fixture, model_name)


def check_judges(workdir, model_row, port, fake, say=print, fixture=None, build=None):
    fixture = fixture or load_fixture()
    if previous_pass(workdir, fixture, model_row["name"]):
        say("judge canary: passed earlier with the same prompts and model; not repeated")
        return None
    if fake:
        curator, reviewer = fake_judges(fixture)
    else:
        from popper_upgrade.models import popper_kwargs_for
        from popper_upgrade.run import build_agents, uses_guided_extraction

        kwargs = {**popper_kwargs_for(model_row, port), "domain": DOMAIN}
        curator, reviewer, _ = (build or build_agents)(kwargs, True, True, False, uses_guided_extraction(model_row))
    report = run_judge_canary(curator, reviewer, fixture, model_row["name"], fake)
    (Path(workdir) / REPORT).write_text(json.dumps(report, indent=2), encoding="utf-8")
    counts = report["counts"]
    say(f"judge canary {report['verdict']}: " + ", ".join(f"{name} {value}" for name, value in counts.items()))
    if report["verdict"] == ERROR:
        raise JudgeCallsFailed(_calls_failed(report))
    if report["verdict"] != PASS:
        raise JudgeCanaryFailed("judge canary failed: " + "; ".join(report["failures"]))
    return report
