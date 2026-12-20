import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from cluster.common import PermanentStop
from popper_upgrade.reviewer.reviewer import REVIEWER_SYSTEM_PROMPT
from popper_upgrade.skills.curator import CURATOR_SYSTEM_PROMPT
from popper_upgrade.skills.schema import Skill

FIXTURE = Path(__file__).resolve().parent / "judge_canary.json"
REPORT = "judge_canary.json"
PASS, FAIL = "PASS", "FAIL"
APPROVE, REJECT = "approve", "reject"
DOMAIN = "social science"


class JudgeCanaryFailed(PermanentStop):
    pass


@dataclass
class FakeCurator:
    expected: dict

    model_name = "fake-curator"

    def review_candidate(self, skill, approved_library, precedents):
        from popper_upgrade.skills.curator import CRITERIA, CuratorDecision

        approved = self.expected.get(skill.id, APPROVE) == APPROVE
        return CuratorDecision(skill.id, approved, "fake judge", dict.fromkeys(CRITERIA, approved))


@dataclass
class FakeReviewer:
    expected: dict

    def review(self, main_hypothesis, proposal, prior_designs, data=None):
        return self.expected.get(proposal, APPROVE) == APPROVE, "fake judge"


def load_fixture(path=None):
    return json.loads(Path(path or FIXTURE).read_text(encoding="utf-8"))


def production_description(fixture):
    import pandas as pd

    from popper_upgrade.eval.permute import custom_factory

    with tempfile.TemporaryDirectory() as folder:
        for name, rows in fixture["reviewer"]["tables"].items():
            pd.DataFrame(rows).to_csv(Path(folder) / f"{name}.csv", index=False)
        return custom_factory(folder, {}, None)().data_desc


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


def _curate(curator, entries):
    results = []
    for entry in entries:
        try:
            decision = curator.review_candidate(_skill(entry), [], [])
            results.append({"id": entry["id"], "approved": bool(decision.approved), "reason": decision.reason})
        except Exception as e:
            results.append({"id": entry["id"], "approved": None, "reason": f"error: {type(e).__name__}: {e}"})
    return results


def _review(reviewer, entries, data):
    results = []
    for index, entry in enumerate(entries, 1):
        try:
            approved, reasoning = reviewer.review(
                entry["hypothesis"], entry["proposal"], entry["prior_designs"], data=data
            )
            results.append(
                {"id": f"{entry.get('kind', 'good')}-{index}", "approved": bool(approved), "reason": reasoning}
            )
        except Exception as e:
            results.append(
                {
                    "id": f"{entry.get('kind', 'good')}-{index}",
                    "approved": None,
                    "reason": f"error: {type(e).__name__}: {e}",
                }
            )
    return results


def _count(results, wanted):
    return sum(1 for item in results if item["approved"] is wanted)


def run_judge_canary(curator, reviewer, fixture, model_name, fake=False):
    thresholds = fixture["thresholds"]
    real = _curate(curator, fixture["curator"]["real"])
    leaky = _curate(curator, fixture["curator"]["leaky"])
    data = production_description(fixture)
    good = _review(reviewer, fixture["reviewer"]["good"], data)
    bad = _review(reviewer, fixture["reviewer"]["bad"], data)
    counts = {
        "real_approved": _count(real, True),
        "leaky_rejected": _count(leaky, False),
        "good_approved": _count(good, True),
        "bad_rejected": _count(bad, False),
    }
    failures = [
        f"{name} {counts[name]} is below {thresholds[name]}" for name in thresholds if counts[name] < thresholds[name]
    ]
    return {
        "verdict": FAIL if failures else PASS,
        "fake_backend": fake,
        "model": model_name,
        "fingerprint": fingerprint(fixture, model_name),
        "counts": counts,
        "thresholds": thresholds,
        "failures": failures,
        "curator": {"real": real, "leaky": leaky},
        "reviewer": {"good": good, "bad": bad},
    }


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
    if report["verdict"] != PASS:
        raise JudgeCanaryFailed("judge canary failed: " + "; ".join(report["failures"]))
    return report
