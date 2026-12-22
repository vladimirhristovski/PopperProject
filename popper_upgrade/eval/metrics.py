import hashlib
import math
import statistics
from collections import defaultdict

from popper_upgrade.skills.schema import ERROR_REASON_PREFIX


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _rate(k, n):
    return {"n": n, "k": k, "rate": k / n if n else None, "ci": wilson(k, n)}


def completed(runs):
    return [run for run in runs if run.get("status") == "completed"]


def errored(runs):
    return [run for run in runs if run.get("status") == "error"]


def type1(runs):
    permuted = [run for run in completed(runs) if run.get("permuted")]
    return _rate(sum(1 for run in permuted if run.get("res")), len(permuted))


def power(runs):
    positives = [run for run in completed(runs) if run.get("answer") is True]
    return _rate(sum(1 for run in positives if run.get("res")), len(positives))


def _labelled(runs):
    return [run for run in completed(runs) if isinstance(run.get("answer"), bool)]


def accuracy(runs):
    labelled = _labelled(runs)
    return _rate(sum(1 for run in labelled if bool(run.get("res")) == run["answer"]), len(labelled))


def blinding(runs):
    files = [run.get("blocked_attempts") or 0 for run in runs]
    processes = [run.get("blocked_processes") or 0 for run in runs]
    return {
        "n_runs": len(runs),
        "runs_blocked": sum(1 for count in files if count),
        "blocked_attempts": sum(files),
        "runs_blocked_processes": sum(1 for count in processes if count),
        "blocked_processes": sum(processes),
    }


def reference_verdicts(runs):
    verdicts = {}
    for run in runs:
        if run.get("permuted") or "hypothesis" not in run:
            continue
        key = (run.get("task"), run["hypothesis"])
        answer = run.get("answer")
        verdicts[key] = answer if isinstance(answer, bool) else verdicts.get(key)
    return [
        {"task": task, "hypothesis": text, "verdict": verdict} for (task, text), verdict in sorted(verdicts.items())
    ]


def _is_zero_test(run):
    return run.get("status") == "completed" and run.get("n_tests") == 0


def zero_tests(runs):
    kept = [run for run in runs if not _is_zero_test(run)]
    return {
        "n": len(runs) - len(kept),
        "type1": type1(kept),
        "power": power(kept),
        "accuracy": accuracy(kept),
    }


def error_rate(runs):
    n_errors = len(errored(runs))
    return _rate(n_errors, n_errors + len(completed(runs)))


def _key(run):
    if "hypothesis" not in run or "arm" not in run:
        return ("id", run.get("id"))
    return (
        run.get("model_name"),
        run["arm"],
        run.get("task"),
        run["hypothesis"],
        run.get("replicate"),
        bool(run.get("permuted")),
    )


def final_runs(runs):
    best = {}
    for run in runs:
        key = _key(run)
        held = best.get(key)
        if held is None or run.get("status") == "completed" or held.get("status") != "completed":
            best[key] = run
    return list(best.values())


def total(values):
    values = [value for value in values if value is not None]
    return sum(values) if values else None


def attempts(runs):
    return {
        "n_attempts": len(runs),
        "errored_attempts": len(errored(runs)),
        "tokens_in": total(run.get("tokens_in") for run in runs),
        "tokens_out": total(run.get("tokens_out") for run in runs),
        "cost_usd": total(run.get("cost_usd") for run in runs),
    }


def truncation(runs):
    counts = [_length_count(run) for run in completed(runs)]
    return {"runs_truncated": sum(1 for count in counts if count), "length_finishes": sum(counts)}


def _length_count(run):
    reasons = run.get("finish_reasons")
    if isinstance(reasons, dict):
        return int(reasons.get("length") or 0)
    return int(run.get("n_length") or 0)


def _summary(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"mean": None, "median": None}
    return {"mean": statistics.fmean(values), "median": statistics.median(values)}


def cost(runs):
    done = completed(runs)
    keys = ("tokens_in", "tokens_out", "n_tests", "wall_time_s", "cost_usd")
    result = {key: _summary(run.get(key) for run in done) for key in keys}
    tests = defaultdict(int)
    for run in done:
        if run.get("n_tests") is not None:
            tests[str(run["n_tests"])] += 1
    result["n_tests_dist"] = dict(sorted(tests.items(), key=lambda item: float(item[0])))
    return result


def _sum_counts(runs, key):
    return sum(run.get(key) or 0 for run in runs)


def reviewer_stats(runs, reviews):
    run_ids = {run["id"] for run in runs if "id" in run}
    own = [review for review in reviews if review["run_id"] in run_ids]
    unreviewed = _sum_counts(runs, "reviewer_unreviewed")
    designs = len(own) + unreviewed
    outage = {
        "errors": _sum_counts(runs, "reviewer_errors"),
        "unreviewed": unreviewed,
        "designs": designs,
        "unreviewed_fraction": unreviewed / designs if designs else None,
    }
    attempts = defaultdict(int)
    overridden = set()
    for review in own:
        key = (review["run_id"], review["round"])
        attempts[key] = max(attempts[key], review["attempt"])
        if review.get("overridden"):
            overridden.add(key)
    if not own:
        return {"n_reviews": 0, "rejection_rate": None, "override_rate": None, "mean_attempts": None, **outage}
    return {
        "n_reviews": len(own),
        "rejection_rate": sum(1 for review in own if not review["approved"]) / len(own),
        "override_rate": len(overridden) / len(attempts),
        "mean_attempts": statistics.fmean(attempts.values()),
        **outage,
    }


def curator_errors(runs, decisions):
    run_ids = {run["id"] for run in runs if "id" in run}
    failed = sum(
        1
        for row in decisions
        if row.get("run_id") in run_ids and str(row.get("reason") or "").startswith(ERROR_REASON_PREFIX)
    )
    candidates = _sum_counts(runs, "curator_errors")
    return {"n": failed + candidates, "decisions": failed, "candidates": candidates}


def context_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def curator_agreement(decisions, references):
    reference = {(row["skill_id"], row["context_hash"]): row["verdict"] for row in references}
    pairs = [
        (row["verdict"], reference[(row["skill_id"], row["context_hash"])])
        for row in decisions
        if (row["skill_id"], row["context_hash"]) in reference
    ]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    agreement = sum(1 for a, b in pairs if a == b) / n
    labels = {label for pair in pairs for label in pair}
    expected = sum(
        (sum(1 for a, _ in pairs if a == label) / n) * (sum(1 for _, b in pairs if b == label) / n)
        for label in labels
    )
    kappa = 1.0 if expected == 1 else (agreement - expected) / (1 - expected)
    return {"n": n, "agreement": agreement, "kappa": kappa}


def skill_usage(run_skills, run_ids=None):
    injected = [row for row in run_skills if row["role"] == "injected"]
    counts = defaultdict(int)
    for row in injected:
        counts[row["run_id"]] += 1
    ids = set(run_ids) if run_ids is not None else set(counts)
    if not ids:
        return {"n_runs": 0, "injections_per_run": None, "share_with_injection": None}
    return {
        "n_runs": len(ids),
        "injections_per_run": sum(counts[run_id] for run_id in ids) / len(ids),
        "share_with_injection": sum(1 for run_id in ids if counts[run_id] > 0) / len(ids),
    }
