import argparse
import csv
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from popper_upgrade.answers.items import NO_POSITIVE_VERDICTS
from popper_upgrade.eval import audit, metrics
from popper_upgrade.eval.controls import flags_for_arm
from popper_upgrade.skills.schema import ERROR_REASON_PREFIX

RATE_METRICS = ("type1", "power", "accuracy", "error_rate")
LEARN_PHASE = "learn"


def _fetch_runs(conn, experiment_id):
    rows = conn.execute("select * from runs.runs where experiment_id = %s order by created_at, id", (experiment_id,))
    return [{**row, "id": str(row["id"])} for row in rows.fetchall()]


def _fetch_reviews(conn, run_ids):
    rows = conn.execute(
        "select run_id::text as run_id, round, attempt, approved, overridden from runs.design_reviews "
        "where run_id::text = any(%s::text[])",
        (run_ids,),
    )
    return rows.fetchall()


def _fetch_run_skills(conn, run_ids):
    rows = conn.execute(
        "select run_id::text as run_id, skill_id::text as skill_id, role from runs.run_skills "
        "where run_id::text = any(%s::text[])",
        (run_ids,),
    )
    return rows.fetchall()


def _fetch_curator_decisions(conn, run_ids):
    rows = conn.execute(
        "select d.run_id::text as run_id, d.skill_id::text as skill_id, d.verdict, d.reason, r.hypothesis "
        "from skills.skill_decisions d join runs.runs r on r.id = d.run_id "
        "where d.trigger = 'pre_run' and d.decider = 'curator' and d.run_id::text = any(%s::text[])",
        (run_ids,),
    )
    return [
        {**row, "context_hash": metrics.context_hash(row["hypothesis"])} for row in rows.fetchall()
    ]


def _fetch_references(conn):
    rows = conn.execute(
        "select skill_id::text as skill_id, context_hash, verdict from registry.curation_references"
    )
    return rows.fetchall()


def _warnings(reference):
    if reference and not any(entry["verdict"] is True for entry in reference):
        return [f"{NO_POSITIVE_VERDICTS}; only Type-I error and accuracy against the False verdicts can be read"]
    return []


def _consistency_warnings(experiments, runs):
    found = {
        "data hash": [row["spec"].get("data_sha256") for row in experiments]
        + [run.get("data_sha256") for run in runs],
        "library snapshot": [run.get("library_snapshot_id") for run in runs],
    }
    warnings = []
    for label, values in found.items():
        distinct = sorted({str(value) for value in values if value})
        if len(distinct) > 1:
            warnings.append(f"more than one {label}: {', '.join(distinct)}")
    return warnings


def _gate_decisions(rows, experiment_id):
    settled = {}
    for row in rows:
        if row.get("run_id") is not None or row.get("experiment_id") != experiment_id:
            continue
        if row.get("trigger") != "pre_run" or row.get("decider") != "curator":
            continue
        key = (row["skill_id"], row["hypothesis"])
        if key not in settled or settled[key]["reason"].startswith(ERROR_REASON_PREFIX):
            settled[key] = {**row, "context_hash": metrics.context_hash(row["hypothesis"])}
    return list(settled.values())


def _applies(row, arm, ids, hypotheses):
    if row.get("run_id") is None:
        return flags_for_arm(arm)[0] and row["hypothesis"] in hypotheses
    return row["run_id"] in ids


def _assemble(experiment, runs, reviews, run_skills, decisions, references, directory=None):
    audits = {run["id"]: audit.load(run, directory) for run in metrics.completed(runs)}
    finals = defaultdict(dict)
    groups = defaultdict(list)
    for run in runs:
        groups[(run["model_name"], run["arm"])].append(run)
    planned = experiment["spec"].get("planned_runs") or {}
    for model in {model for model, _ in groups}:
        for arm in planned:
            groups.setdefault((model, arm), [])
    rows = []
    for (model, arm), attempts in sorted(groups.items()):
        group = metrics.final_runs(attempts)
        ids = {run["id"] for run in group}
        finals[model][arm] = group
        hypotheses = {run["hypothesis"] for run in group}
        group_decisions = [row for row in decisions if _applies(row, arm, ids, hypotheses)]
        n_completed = len(metrics.completed(group))
        n_planned = planned.get(arm)
        rows.append(
            {
                "model": model,
                "arm": arm,
                "n_runs": len(group),
                "attempts": metrics.attempts(attempts),
                "n_completed": n_completed,
                "n_planned": n_planned,
                "completeness": n_completed / n_planned if n_planned else None,
                "type1": metrics.type1(group),
                "power": metrics.power(group),
                "accuracy": metrics.accuracy(group),
                "false_acceptance": metrics.false_acceptance(group),
                "error_rate": metrics.error_rate(attempts),
                "zero_tests": metrics.zero_tests(group),
                "flags": metrics.flag_counts(group, audits),
                "unseen_verdicts": metrics.without_unseen_verdicts(group, audits),
                "all_gave_up": metrics.without_all_gave_up(group, audits),
                "cost": metrics.cost(group),
                "truncation": metrics.truncation(group),
                "reviewer": metrics.reviewer_stats(group, reviews),
                "skill_usage": metrics.skill_usage([row for row in run_skills if row["run_id"] in ids], ids),
                "curator": metrics.curator_agreement(group_decisions, references),
                "curator_errors": metrics.curator_errors(group, group_decisions),
                "control_degenerate": any(run.get("control_degenerate") for run in group),
                "blinding": metrics.blinding(group),
            }
        )
    reference = metrics.reference_verdicts(runs)
    return {
        "experiment": experiment,
        "snapshot_ids": sorted({str(run["library_snapshot_id"]) for run in runs if run.get("library_snapshot_id")}),
        "git_shas": sorted({run["git_sha"] for run in runs if run.get("git_sha")}),
        "prompt_hashes": experiment["spec"].get("prompt_versions", {}),
        "rows": rows,
        "reference": reference,
        "paired": [
            {"model": model, **comparison}
            for model, arms in sorted(finals.items())
            for comparison in metrics.paired_type1(arms)
        ],
        "warnings": _warnings(reference),
        "learning": None,
    }


def _learning_spend(runs):
    spend = metrics.attempts(runs)
    return {key: spend[key] for key in ("tokens_in", "tokens_out", "cost_usd")}


def _db_learning(conn, experiment, runs):
    learn_id = experiment["spec"].get("learn_experiment_id")
    if not learn_id:
        return None
    learn = conn.execute("select spec from runs.experiments where id = %s", (learn_id,)).fetchone()
    learn_runs = conn.execute(
        "select id::text as id, status, tokens_in, tokens_out, cost_usd from runs.runs where experiment_id = %s",
        (learn_id,),
    ).fetchall()
    ids = [run["id"] for run in learn_runs]
    candidates = conn.execute(
        "select approved from skills.skills where source_run_id::text = any(%s::text[])", (ids,)
    ).fetchall()
    snapshot_ids = sorted({str(run["library_snapshot_id"]) for run in runs if run.get("library_snapshot_id")})
    snapshot = (
        conn.execute(
            "select id::text as id, content_hash, skill_ids from registry.library_snapshots "
            "where id::text = any(%s::text[])",
            (snapshot_ids,),
        ).fetchone()
        if snapshot_ids
        else None
    )
    approved_total = conn.execute(
        "select count(*) as n from skills.skills where approved is true and id::text = any(%s::text[])",
        (list(snapshot["skill_ids"]) if snapshot else [],),
    ).fetchone()["n"]
    learned = sum(1 for row in candidates if row["approved"] is True)
    return {
        "experiment_id": learn_id,
        "n_planned": sum(((learn or {}).get("spec") or {}).get("planned_runs", {}).values()) or None,
        "n_runs": len(learn_runs),
        "n_completed": sum(1 for run in learn_runs if run["status"] == "completed"),
        "n_errors": sum(1 for run in learn_runs if run["status"] == "error"),
        **_learning_spend(learn_runs),
        "candidates": len(candidates),
        "learned_skills": learned,
        "approved_skills": approved_total,
        "empty_library": approved_total == 0,
        "frozen_snapshot_id": snapshot["id"] if snapshot else None,
        "content_hash": snapshot["content_hash"] if snapshot else None,
    }


def build_report(conn, experiment_id):
    experiment = conn.execute(
        "select id::text as id, name, spec, status from runs.experiments where id = %s", (experiment_id,)
    ).fetchone()
    if experiment is None:
        raise KeyError(experiment_id)
    runs = _fetch_runs(conn, experiment_id)
    run_ids = [run["id"] for run in runs]
    report = _assemble(
        experiment,
        runs,
        _fetch_reviews(conn, run_ids),
        _fetch_run_skills(conn, run_ids),
        _fetch_curator_decisions(conn, run_ids),
        _fetch_references(conn),
    )
    report["warnings"] += _consistency_warnings([experiment], runs)
    report["learning"] = _db_learning(conn, experiment, runs)
    return report


def _read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bundle_learning(directory, experiments, merged_runs, learn_id):
    learns = [row for row in experiments if row["spec"].get("phase") == LEARN_PHASE]
    if not learns:
        return None
    learn = next((row for row in learns if row["id"] == learn_id), learns[0])
    runs = [run for run in merged_runs.values() if run.get("experiment_id") == learn["id"]]
    info_path = Path(directory) / "freeze.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    return {
        "experiment_id": learn["id"],
        "n_planned": sum((learn.get("spec") or {}).get("planned_runs", {}).values()) or None,
        "n_runs": len(runs),
        "n_completed": sum(1 for run in runs if run.get("status") == "completed"),
        "n_errors": sum(1 for run in runs if run.get("status") == "error"),
        **_learning_spend(runs),
        "candidates": info.get("candidates"),
        "learned_skills": info.get("learned_skills"),
        "approved_skills": info.get("approved_skills"),
        "empty_library": info.get("empty_library", False),
        "frozen_snapshot_id": info.get("snapshot_id"),
        "content_hash": info.get("content_hash"),
    }


def report_from_bundle(directory, experiment_id=None, references=()):
    directory = Path(directory)
    all_experiments = _read_jsonl(directory / "experiments.jsonl")
    experiments = all_experiments
    if experiment_id is not None:
        experiments = [row for row in experiments if row["id"] == experiment_id]
    else:
        experiments = [row for row in experiments if row["spec"].get("phase") != LEARN_PHASE] or experiments
    if not experiments:
        raise KeyError(experiment_id)
    merged = {}
    for entry in _read_jsonl(directory / "runs.jsonl"):
        merged[entry["id"]] = {**merged.get(entry["id"], {}), **entry}
    held = defaultdict(int)
    for run in merged.values():
        held[run.get("experiment_id")] += 1
    row = max(experiments, key=lambda entry: (held[entry["id"]], entry["id"]))
    experiment = {key: row[key] for key in ("id", "name", "spec", "status")}
    runs = sorted(
        (run for run in merged.values() if run.get("experiment_id") == experiment["id"]),
        key=lambda run: (run["created_at"], run["id"]),
    )
    by_id = {run["id"]: run for run in runs}
    reviews = [row for row in _read_jsonl(directory / "design_reviews.jsonl") if row["run_id"] in by_id]
    run_skills = [row for row in _read_jsonl(directory / "run_skills.jsonl") if row["run_id"] in by_id]
    recorded = _read_jsonl(directory / "skill_decisions.jsonl")
    decisions = [
        {**row, "context_hash": metrics.context_hash(by_id[row["run_id"]]["hypothesis"])}
        for row in recorded
        if row.get("run_id") in by_id and row.get("trigger") == "pre_run" and row.get("decider") == "curator"
    ] + _gate_decisions(recorded, experiment["id"])
    report = _assemble(experiment, runs, reviews, run_skills, decisions, list(references), directory)
    learn_id = experiment["spec"].get("learn_experiment_id")
    report["learning"] = _bundle_learning(directory, all_experiments, merged, learn_id)
    ids = {entry["id"] for entry in experiments}
    if len(ids) > 1:
        report["warnings"].append(
            f"more than one experiment: {', '.join(sorted(ids))}; only {experiment['id']} "
            f"({held[experiment['id']]} attempts) is reported"
        )
    report["warnings"] += _consistency_warnings(
        experiments, [run for run in merged.values() if run.get("experiment_id") in ids]
    )
    learns = sorted({entry["id"] for entry in all_experiments if entry["spec"].get("phase") == LEARN_PHASE})
    if len(learns) > 1:
        report["warnings"].append(
            f"more than one experiment in the learning phase: {', '.join(learns)}; only "
            f"{report['learning']['experiment_id']} is summarised"
        )
    return report


def report_from_parts(paths, experiment_id=None, references=()):
    from popper_upgrade.db.bundle import merge_parts

    with tempfile.TemporaryDirectory() as scratch:
        merge_parts(paths, scratch)
        _gather_trajectories(paths, Path(scratch) / audit.TRAJECTORIES)
        return report_from_bundle(scratch, experiment_id, references)


def _gather_trajectories(paths, target):
    from popper_upgrade.db.bundle import _opened

    target.mkdir(exist_ok=True)
    for path in paths:
        with _opened(path) as directory:
            for source in (directory / audit.TRAJECTORIES).glob("*.json"):
                shutil.copyfile(source, target / source.name)


def _flatten(prefix, value, out):
    if prefix.endswith("_dist"):
        out[prefix] = json.dumps(value)
    elif isinstance(value, dict):
        for key, inner in value.items():
            _flatten(f"{prefix}_{key}" if prefix else key, inner, out)
    elif isinstance(value, tuple | list) and prefix.endswith("_ci"):
        out[f"{prefix}_low"], out[f"{prefix}_high"] = value
    elif prefix.endswith("_ci"):
        out[f"{prefix}_low"] = out[f"{prefix}_high"] = None
    else:
        out[prefix] = value


def flatten_row(row):
    out = {}
    _flatten("", row, out)
    return out


def _fmt_rate(metric):
    if metric["n"] == 0:
        return "n=0"
    low, high = metric["ci"]
    return f"{metric['k']}/{metric['n']} = {metric['rate']:.3f} [{low:.3f}, {high:.3f}]"


def _fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def _dist(counts):
    return ", ".join(f"{tests}: {count}" for tests, count in counts.items()) or "-"


def _sum_tokens(spend):
    return metrics.total([spend["tokens_in"], spend["tokens_out"]])


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _label(row):
    return f"{row['arm']} (control_degenerate)" if row["control_degenerate"] else row["arm"]


def _render_learning(learning):
    if learning is None:
        return ""
    lines = [
        "## Learning phase (before the library was frozen)",
        "",
        f"- learning runs: {learning['n_runs']} ({learning['n_completed']} completed, {learning['n_errors']} errors)"
        + (f", {learning['n_planned']} planned" if learning.get("n_planned") else ""),
        f"- learning spend: {_fmt(learning.get('tokens_in'), 0)} tokens in, {_fmt(learning.get('tokens_out'), 0)} "
        f"tokens out, cost USD {_fmt(learning.get('cost_usd'), 2)}",
        f"- candidate skills proposed: {learning['candidates']}",
        f"- new skills approved: {learning['learned_skills']}",
        f"- approved skills in the frozen library: {learning['approved_skills']}",
        f"- frozen library snapshot: `{learning['frozen_snapshot_id']}` (content hash `{learning['content_hash']}`)",
    ]
    if learning["empty_library"]:
        lines.append("- **empty_library**: nothing was approved, so the skill arms below ran without any skills")
    return "\n".join(lines) + "\n\n"


def _render_reference(reference):
    if not reference:
        return ""
    shown = {True: "True", False: "False", None: "undetermined"}
    table = _table(
        ["task", "hypothesis", "reference verdict"],
        [[str(entry["task"]), entry["hypothesis"], shown[entry["verdict"]]] for entry in reference],
    )
    return f"## Reference verdicts\n\n{table}\n\n"


def _render_flags(rows):
    table = _table(
        ["model", "arm", "audited", "unknown", "unrun final", "unseen p", "gave up", "no model output", "overflow"],
        [
            [
                row["model"],
                _label(row),
                str(row["flags"]["audited"]),
                str(row["flags"]["unknown"]),
                *(f"{row['flags'][name]['runs']} ({row['flags'][name]['tests']})" for name in audit.FLAGS),
            ]
            for row in rows
        ],
    )
    note = (
        "Completed runs with the flag, and in brackets the tests with it. A run has no model output when its last "
        "accepted test has none. Runs without a readable trajectory are unknown and stay in every rate. "
        "Verdicts are as POPPER produced them."
    )
    return f"## Trajectory flags\n\n{table}\n\n{note}\n\n"


def _render_flag_sensitivity(rows):
    sections = [
        ("unseen_verdicts", "verdicts that depend on an unseen p-value"),
        ("all_gave_up", "runs where every test gave up"),
    ]
    out = []
    for key, title in sections:
        table = _table(
            ["model", "arm", "excluded runs", "Type-I", "power", "accuracy"],
            [
                [
                    row["model"],
                    _label(row),
                    str(row[key]["n"]),
                    _fmt_rate(row[key]["type1"]),
                    _fmt_rate(row[key]["power"]),
                    _fmt_rate(row[key]["accuracy"]),
                ]
                for row in rows
            ],
        )
        out.append(f"## Sensitivity excluding {title}\n\n{table}\n\n")
    return "".join(out)


def _render_paired(paired):
    if not paired:
        return ""
    overall = _table(
        ["model", "arm A", "arm B", "pairs", "Type-I A", "Type-I B", "difference A-B", "only A", "only B",
         "exact McNemar p"],
        [
            [
                entry["model"],
                entry["arm_a"],
                entry["arm_b"],
                str(entry["n_pairs"]),
                f"{entry['rejections_a']}/{entry['n_pairs']}",
                f"{entry['rejections_b']}/{entry['n_pairs']}",
                f"{entry['difference']:+.3f}",
                str(entry["only_a"]),
                str(entry["only_b"]),
                f"{entry['p_value']:.4f}",
            ]
            for entry in paired
        ],
    )
    detail = _table(
        ["model", "hypothesis", "arm A", "arm B", "pairs", "rejections A", "rejections B", "only A", "only B"],
        [
            [
                entry["model"],
                row["hypothesis"],
                entry["arm_a"],
                entry["arm_b"],
                *(str(row[key]) for key in ("n_pairs", "rejections_a", "rejections_b", "only_a", "only_b")),
            ]
            for entry in paired
            for row in entry["hypotheses"]
        ],
    )
    note = (
        "Pairs are completed runs of two arms on the same permuted table (task, hypothesis, permutation seed, "
        "replicate). The Wilson intervals elsewhere in this report treat runs as independent, although runs of one "
        "hypothesis share the same data."
    )
    return f"## Paired arm comparison on permuted tables\n\n{overall}\n\n{note}\n\n{detail}\n\n"


def render_markdown(report):
    experiment = report["experiment"]
    rows = report["rows"]
    outcomes = _table(
        ["model", "arm", "attempts", "failed attempts", "runs", "completed", "planned", "complete", "error rate",
         "Type-I", "false acceptance (original, reference False)", "power", "accuracy"],
        [
            [
                row["model"],
                _label(row),
                str(row["attempts"]["n_attempts"]),
                str(row["attempts"]["errored_attempts"]),
                str(row["n_runs"]),
                str(row["n_completed"]),
                "-" if row["n_planned"] is None else str(row["n_planned"]),
                "-" if row["completeness"] is None else f"{row['completeness']:.0%}",
                _fmt_rate(row["error_rate"]),
                _fmt_rate(row["type1"]),
                _fmt_rate(row["false_acceptance"]),
                _fmt_rate(row["power"]),
                _fmt_rate(row["accuracy"]),
            ]
            for row in rows
        ],
    )
    costs = _table(
        ["model", "arm", "tokens in", "tokens out", "cost USD", "tests", "tests distribution", "wall s",
         "truncated runs", "length finishes", "all-attempt tokens", "all-attempt cost USD"],
        [
            [
                row["model"],
                _label(row),
                _fmt(row["cost"]["tokens_in"]["mean"], 0),
                _fmt(row["cost"]["tokens_out"]["mean"], 0),
                _fmt(row["cost"]["cost_usd"]["mean"], 3),
                _fmt(row["cost"]["n_tests"]["mean"]),
                _dist(row["cost"]["n_tests_dist"]),
                _fmt(row["cost"]["wall_time_s"]["mean"]),
                str(row["truncation"]["runs_truncated"]),
                str(row["truncation"]["length_finishes"]),
                _fmt(_sum_tokens(row["attempts"]), 0),
                _fmt(row["attempts"]["cost_usd"], 2),
            ]
            for row in rows
        ],
    )
    skills = _table(
        ["model", "arm", "injections/run", "runs with injection", "reviews", "rejection rate", "override rate",
         "mean attempts", "reviewer errors", "unreviewed", "unreviewed share", "curator n", "curator agreement",
         "curator kappa", "curator errors"],
        [
            [
                row["model"],
                _label(row),
                _fmt(row["skill_usage"]["injections_per_run"], 2),
                _fmt(row["skill_usage"]["share_with_injection"], 2),
                str(row["reviewer"]["n_reviews"]),
                _fmt(row["reviewer"]["rejection_rate"], 2),
                _fmt(row["reviewer"]["override_rate"], 2),
                _fmt(row["reviewer"]["mean_attempts"], 2),
                str(row["reviewer"]["errors"]),
                str(row["reviewer"]["unreviewed"]),
                _fmt(row["reviewer"]["unreviewed_fraction"], 2),
                str(row["curator"]["n"]),
                _fmt(row["curator"]["agreement"], 2),
                _fmt(row["curator"]["kappa"], 2),
                str(row["curator_errors"]["n"]),
            ]
            for row in rows
        ],
    )
    sensitivity = _table(
        ["model", "arm", "zero-test runs", "Type-I excl. zero-test", "power excl. zero-test",
         "accuracy excl. zero-test"],
        [
            [
                row["model"],
                _label(row),
                str(row["zero_tests"]["n"]),
                _fmt_rate(row["zero_tests"]["type1"]),
                _fmt_rate(row["zero_tests"]["power"]),
                _fmt_rate(row["zero_tests"]["accuracy"]),
            ]
            for row in rows
        ],
    )
    blinding = _table(
        [
            "model",
            "arm",
            "runs",
            "runs with a refused file access",
            "refused file accesses",
            "runs with a refused program start",
            "refused program starts",
        ],
        [
            [
                row["model"],
                _label(row),
                str(row["blinding"]["n_runs"]),
                str(row["blinding"]["runs_blocked"]),
                str(row["blinding"]["blocked_attempts"]),
                str(row["blinding"]["runs_blocked_processes"]),
                str(row["blinding"]["blocked_processes"]),
            ]
            for row in rows
        ],
    )
    spec = json.dumps(experiment["spec"], indent=2, sort_keys=True)
    learning = _render_learning(report.get("learning"))
    warnings = "".join(f"> **WARNING:** {line}\n\n" for line in report.get("warnings", []))
    reference = _render_reference(report.get("reference", []))
    prompts = "\n".join(f"- {role}: `{digest}`" for role, digest in sorted(report["prompt_hashes"].items()))
    return (
        f"# {experiment['name']}\n\n"
        f"- experiment id: `{experiment['id']}`\n"
        f"- library snapshot id: {', '.join(f'`{i}`' for i in report['snapshot_ids']) or '-'}\n"
        f"- git SHA: {', '.join(f'`{i}`' for i in report['git_shas']) or '-'}\n\n"
        f"{warnings}{learning}{reference}## Outcomes\n\n{outcomes}\n\n"
        f"{_render_paired(report.get('paired'))}{_render_flags(rows)}{_render_flag_sensitivity(rows)}"
        f"## Sensitivity excluding runs that stopped with zero tests\n\n{sensitivity}\n\n"
        f"## Cost\n\n{costs}\n\n## Skills, reviewer and curator\n\n{skills}\n\n"
        f"## Blinding\n\n{blinding}\n\n## Prompt hashes\n\n{prompts}\n\n## Experiment spec\n\n```json\n{spec}\n```\n"
    )


def write_report(report, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = [flatten_row(row) for row in report["rows"]]
    columns = list(flat[0]) if flat else ["model", "arm"]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)
    (out_dir / "summary.md").write_text(render_markdown(report), encoding="utf-8")


def _parts_main(argv):
    parser = argparse.ArgumentParser(prog="python -m popper_upgrade.eval.report parts")
    parser.add_argument("out_dir")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)
    write_report(report_from_parts(args.paths), args.out_dir)
    print(Path(args.out_dir) / "summary.md")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "parts":
        return _parts_main(argv[1:])
    parser = argparse.ArgumentParser(prog="python -m popper_upgrade.eval.report")
    parser.add_argument("experiment_id")
    parser.add_argument("out_dir")
    args = parser.parse_args(argv)
    from popper_upgrade.db.connection import connect

    with connect() as conn:
        write_report(build_report(conn, args.experiment_id), args.out_dir)
    print(Path(args.out_dir) / "summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
