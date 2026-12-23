import json
import os
import statistics
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from popper_upgrade.answers.items import write_atomic
from popper_upgrade.db.rows import run_key

RUNS = "runs.jsonl"
EXPERIMENTS = "experiments.jsonl"
PLAN = "plan.json"
LEARN = "learn"
EVALUATE = "evaluate"
STALE_MESSAGE = "the job stopped before this run finished"
OUTAGE_MESSAGE = "the model server stopped before this run finished"
UNCOUNTED_ERRORS = (STALE_MESSAGE, OUTAGE_MESSAGE)
MAX_ATTEMPTS = 3
BUNDLE_DIR = "bundle"


def now():
    return datetime.now(timezone.utc)


def _parses(line):
    try:
        json.loads(line.decode("utf-8"))
    except ValueError:
        return False
    return True


def read_lines(path):
    path = Path(path)
    if not path.exists():
        return []
    lines = [line for line in path.read_bytes().split(b"\n") if line.strip()]
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except ValueError as error:
            if number < len(lines):
                raise ValueError(f"{path} is damaged at line {number}: {error}") from error
            print(f"warning: ignored the damaged last line of {path}", file=sys.stderr)
    return rows


def repair_tails(directory):
    for path in sorted(Path(directory).glob("*.jsonl")):
        data = path.read_bytes()
        body = data.rstrip()
        if not body:
            continue
        start = body.rfind(b"\n") + 1
        if not _parses(body[start:]):
            fixed = data[:start]
            print(f"warning: dropped the damaged last line of {path}", file=sys.stderr)
        elif not data.endswith(b"\n"):
            fixed = data + b"\n"
        else:
            continue
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(fixed)
        os.replace(temp, path)


def write_lines(path, rows):
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def merged_runs(directory):
    merged = {}
    for row in read_lines(Path(directory) / RUNS):
        merged[row["id"]] = {**merged.get(row["id"], {}), **row}
    return merged


def mark_runs_error(bundle, run_ids, message):
    run_ids = list(run_ids)
    if run_ids:
        with (Path(bundle) / RUNS).open("a", encoding="utf-8") as handle:
            for run_id in run_ids:
                row = {"id": run_id, "status": "error", "error": message, "finished_at": now().isoformat()}
                handle.write(json.dumps(row) + "\n")
    return len(run_ids)


def record_failed_run(bundle, key, message, experiment_id=None):
    model, arm, task, hypothesis, replicate, permuted = key
    stamp = now().isoformat()
    row = {
        "id": str(uuid.uuid4()),
        "status": "error",
        "error": message,
        "environment": "cluster",
        "created_at": stamp,
        "finished_at": stamp,
        "model_name": model,
        "arm": arm,
        "task": task,
        "hypothesis": hypothesis,
        "replicate": replicate,
        "permuted": permuted,
        **({"experiment_id": experiment_id} if experiment_id else {}),
    }
    Path(bundle).mkdir(parents=True, exist_ok=True)
    with (Path(bundle) / RUNS).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    return row["id"]


def close_stale_runs(bundle):
    stale = [run_id for run_id, row in merged_runs(bundle).items() if row.get("status") == "running"]
    return mark_runs_error(bundle, stale, STALE_MESSAGE)


def final_runs(bundle):
    best = {}
    for row in merged_runs(bundle).values():
        key = run_key(row)
        held = best.get(key)
        if held is None or row.get("status") == "completed" or held.get("status") != "completed":
            best[key] = row
    return list(best.values())


def counts_as_attempt(row):
    return row.get("status") == "error" and not str(row.get("error") or "").startswith(UNCOUNTED_ERRORS)


def _attempts(bundle):
    attempts = Counter()
    completed = set()
    phases = experiment_phases(bundle)
    for row in merged_runs(bundle).values():
        if run_phase(row, phases) != EVALUATE:
            continue
        key = run_key(row)
        if row.get("status") == "completed":
            completed.add(key)
        elif counts_as_attempt(row):
            attempts[key] += 1
    return attempts, completed


def outage_count(bundle):
    return sum(
        1
        for row in merged_runs(bundle).values()
        if row.get("status") == "error" and str(row.get("error") or "").startswith(OUTAGE_MESSAGE)
    )


def attempt_count(bundle):
    attempts, _ = _attempts(bundle)
    return sum(attempts.values())


def exhausted_keys(bundle, limit=MAX_ATTEMPTS):
    attempts, completed = _attempts(bundle)
    return {key for key, count in attempts.items() if count >= limit and key not in completed}


def abandoned_runs(bundle, limit=MAX_ATTEMPTS):
    exhausted = exhausted_keys(bundle, limit)
    return [row for row in final_runs(bundle) if row.get("status") != "completed" and run_key(row) in exhausted]


def settled_runs(bundle, limit=MAX_ATTEMPTS):
    exhausted = exhausted_keys(bundle, limit)
    return [row for row in final_runs(bundle) if row.get("status") == "completed" or run_key(row) in exhausted]


def experiment_phases(bundle):
    return {
        row["id"]: (row.get("spec") or {}).get("phase") or EVALUATE for row in read_lines(Path(bundle) / EXPERIMENTS)
    }


def run_phase(row, phases):
    return phases.get(row.get("experiment_id"), EVALUATE)


def _parse(stamp):
    try:
        return datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return None


def run_seconds(row):
    wall = row.get("wall_time_s")
    if isinstance(wall, int | float) and wall >= 0:
        return float(wall)
    started, finished = _parse(row.get("created_at")), _parse(row.get("finished_at"))
    if started is None or finished is None:
        return None
    return max(0.0, (finished - started).total_seconds())


def phase_median_seconds(bundle, phase, arm=None):
    phases = experiment_phases(bundle)
    values = [
        run_seconds(row)
        for row in merged_runs(bundle).values()
        if row.get("status") == "completed"
        and run_phase(row, phases) == phase
        and (arm is None or row.get("arm") == arm)
    ]
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def load_plan(bundle):
    path = Path(bundle) / PLAN
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_plan(bundle, plan):
    Path(bundle).mkdir(parents=True, exist_ok=True)
    write_atomic(Path(bundle) / PLAN, json.dumps(plan, indent=2))
