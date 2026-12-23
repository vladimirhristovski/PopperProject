import argparse
import json
import os
import sys
import time
import urllib.request
import uuid
from dataclasses import replace
from pathlib import Path

from popper_upgrade.answers.manifest import recorded_data_sha256
from popper_upgrade.db.registry_repo import prompt_hash
from popper_upgrade.eval.benchmark import discoverybench_examples, gender_examples
from popper_upgrade.eval.controls import flags_for_arm, source_for_arm
from popper_upgrade.eval.learning import db_learning
from popper_upgrade.eval.readiness import curate_evaluation
from popper_upgrade.eval.spec import (
    LEARN_ARM,
    check_snapshot_isolation,
    expand,
    expand_learning,
    load_spec,
    planned_counts,
    run_identity,
    source_parts,
)
from popper_upgrade.models import ServingError, check_environment, popper_kwargs_for, serving_for
from popper_upgrade.run import (
    build_agents,
    default_data_dir,
    default_trajectory_dir,
    session_wiring,
    uses_guided_extraction,
)
from popper_upgrade.session import RunSession
from popper_upgrade.skills.prompts import PROMPTS

EXIT_SERVER_EXITED = 4
HEALTH_PATH = "/v1/models"
HTTP_OK = 200
EXPERIMENT_NAMESPACE = uuid.UUID("5d3c1c53-7a55-4c4e-9a64-3c2f0b4f6b0a")


class ServerExited(ServingError):
    pass


LEARNING_FAILED = "learning failed"
FAILURE_NUMERATOR = 4
FAILURE_DENOMINATOR = 5
MIN_REVIEWS = 20
MAX_FIRST_APPROVAL_PERCENT = 5
MAX_UNREVIEWED_PERCENT = 20
MIN_UNREVIEWED = 5
MAX_CURATOR_ERROR_PERCENT = 20
MIN_CURATOR_ERRORS = 3
LEARN_RETRIES = 2
RECOVERY = (
    "start again with a fresh work directory (move bundle/ aside) \u2014 "
    "failed learn runs are recorded as completed and are not retried"
)


class LearningFailed(ValueError):
    pass


def server_responding(port, attempts=2, pause=1.0):
    for attempt in range(attempts):
        if attempt:
            time.sleep(pause)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{HEALTH_PATH}", timeout=15) as response:
                if response.status == HTTP_OK:
                    return True
        except Exception:
            continue
    return False


SERVER_PATIENCE_S = 600.0
SERVER_RETRY_PAUSE_S = 10.0
PROC_DIR = "/proc"
SERVER_COMMAND_MARKS = (b"vllm.entrypoints", b"VLLM::")


def _process_stat(pid):
    try:
        fields = Path(PROC_DIR, str(pid), "stat").read_bytes().rsplit(b")", 1)[1].split()
        return fields[0], int(fields[1])
    except (OSError, IndexError, ValueError):
        return None


def _server_pids(parents):
    try:
        entries = [entry for entry in os.listdir(PROC_DIR) if entry.isdigit()]
    except OSError:
        return []
    found = []
    for entry in entries:
        stat = _process_stat(entry)
        if stat is None or stat[1] not in parents:
            continue
        try:
            command = Path(PROC_DIR, entry, "cmdline").read_bytes()
        except OSError:
            continue
        if any(mark in command for mark in SERVER_COMMAND_MARKS):
            found.append(int(entry))
    return found


def server_exit_watch():
    pids = _server_pids({os.getpid(), os.getppid()})

    def exited():
        return bool(pids) and all((_process_stat(pid) or (b"Z",))[0] in (b"Z", b"X") for pid in pids)

    return exited


def await_server(alive):
    if alive():
        return True
    exited = getattr(alive, "exited", None)
    deadline = time.monotonic() + SERVER_PATIENCE_S
    while time.monotonic() < deadline and not (exited is not None and exited()):
        time.sleep(SERVER_RETRY_PAUSE_S)
        if alive():
            return True
    return False


def _liveness(counter, model_row):
    alive = getattr(counter, "alive", None)
    if alive is None and model_row["backend"] == "vllm":

        def probe():
            return server_responding(counter.port)

        probe.exited = server_exit_watch()
        return probe
    return alive or (lambda: True)


def _require_alive(context):
    if await_server(context["alive"]):
        context["started"] += 1
        return
    detail = context["counter"].upstream_error() if hasattr(context["counter"], "upstream_error") else None
    message = (
        f"the vLLM server is no longer responding; stopped before starting the next run "
        f"after {context['started']} runs this session"
    )
    raise ServerExited(f"{message} ({detail})" if detail else message)


def default_snapshot_dir():
    return Path.home() / ".popper_upgrade" / "snapshots"


def current_prompt_hashes():
    return {role: prompt_hash(role, text) for role, text in PROMPTS.items()}


def check_prompt_versions(spec):
    current = current_prompt_hashes()
    stale = sorted(role for role, digest in spec.prompt_versions.items() if current[role] != digest)
    if stale:
        raise ValueError(f"prompt versions differ from the spec for: {', '.join(stale)}")


def apply_overrides(spec, tasks=None, replicates=None):
    changes = {}
    if tasks:
        unknown = set(tasks) - set(spec.test_tasks)
        if unknown:
            raise ValueError(f"not test tasks of {spec.name}: {sorted(unknown)}")
        changes["test_tasks"] = list(tasks)
    if replicates is not None:
        changes["replicates"] = replicates
        stripped = [{k: v for k, v in part.items() if k != "replicates"} for part in source_parts(spec.source)]
        changes["source"] = {**spec.source, "parts": stripped} if "parts" in spec.source else stripped[0]
    return replace(spec, **changes) if changes else spec


def _part_examples(part, source, data_dir, per_task, tasks, sampled, test_examples_limit, require_reference):
    if part["kind"] == "discoverybench":
        path = Path(data_dir) / part["path"]
        return discoverybench_examples(str(path), set(tasks), per_task, part.get("sample") if sampled else None)
    sets = source.registry["hypothesis_sets"]
    name = part["hypothesis_set"]
    if name not in sets:
        raise ValueError(f"hypothesis set {name} is not in the snapshot registry")
    permutable = {row["name"]: row["permutable_columns"] for row in source.registry["datasets"]}
    if not permutable:
        raise ValueError("the snapshot registry has no datasets")
    domain = part.get("domain", "social science")
    examples = []
    task = part.get("task", "gender_bias")
    if task in tasks:
        built = gender_examples(sets[name], data_dir, permutable, task, domain, evaluated=require_reference)
        examples += built[:test_examples_limit]
    train_task = part.get("train_task")
    if train_task and train_task in tasks:
        train = [{"id": None, "text": text} for text in part.get("train_hypotheses", [])]
        examples += gender_examples(train, data_dir, permutable, train_task, domain)
    return examples


def build_examples(
    spec, source, data_dir, per_task=None, tasks=None, sampled=True, test_examples_limit=None, require_reference=False
):
    tasks = spec.test_tasks if tasks is None else tasks
    examples = []
    for part in source_parts(spec.source):
        built = _part_examples(part, source, data_dir, per_task, tasks, sampled, test_examples_limit, require_reference)
        counts = part.get("replicates")
        if counts:
            for example in built:
                example["replicates"] = counts["permuted" if example["permuted"] else "original"]
        examples += built
    return examples


def experiment_id_for(spec, snapshot_id, per_task=None, phase=None, data_sha256=None):
    body = {key: value for key, value in spec.to_dict().items() if key != "models"}
    body["per_task"] = per_task
    if data_sha256:
        body["data_sha256"] = data_sha256
    canonical = json.dumps(body, sort_keys=True)
    prefix = f"{phase}:" if phase else ""
    return str(uuid.uuid5(EXPERIMENT_NAMESPACE, f"{prefix}{snapshot_id}:{canonical}"))


def _model_entry(source, name):
    model = next((m for m in source.registry["models"] if m["name"] == name), None)
    if model is None:
        raise ValueError(f"model {name} is not in the snapshot registry")
    return model


def _open_experiment(sink, spec, experiment_id, per_task, data_sha256=None, **extra):
    if data_sha256:
        extra["data_sha256"] = data_sha256
    sink.create_experiment(
        {
            "id": experiment_id,
            "name": spec.name,
            "spec": {**spec.to_dict(), "per_task": per_task, **extra},
            "status": "open",
        }
    )


def _learn_failures(sink, learn_id):
    read = getattr(sink, "failed_runs", None)
    return read(learn_id) if read is not None else {}


def _may_start_learn_run(run, context):
    if context["stop_requested"] is not None and context["stop_requested"]():
        return False
    if context["budget"] is not None and not context["budget"].may_start("learn", run.arm):
        return False
    _require_alive(context)
    return True


def _raise_unfinished_learning(failures, total):
    errors = sorted({str(error or 'no error recorded') for error in failures.values()})
    raise LearningFailed(
        f"{len(failures)} of {total} learn hypotheses have no completed run after {1 + LEARN_RETRIES} attempts "
        f"each ({'; '.join(errors)}); not freezing a library learned from the rest; "
        "fix the cause and start again to retry them"
    )


def _learn_phase(spec, learning, model_row, examples, popper_kwargs, environment, base_id, per_task, counter, context):
    data_sha256 = context.get("data_sha256")
    learn_id = experiment_id_for(spec, base_id, per_task, "learn", data_sha256)
    _open_experiment(
        learning.sink,
        spec,
        learn_id,
        per_task,
        phase="learn",
        base_snapshot_id=base_id,
        planned_runs={LEARN_ARM: len(examples)},
        data_sha256=data_sha256,
    )
    done = learning.sink.completed_runs(learn_id)
    resolver, recorder = session_wiring(learning.source)
    agents = None
    stopped = False
    for run in expand_learning(spec, model_row, examples, popper_kwargs, environment, learn_id, base_id):
        if run_identity(run) in done:
            continue
        for _ in range(1 + (LEARN_RETRIES if context["learning_stops"] else 0)):
            if not _may_start_learn_run(run, context):
                stopped = True
                break
            if agents is None:
                agents = build_agents(popper_kwargs, True, True, True, uses_guided_extraction(model_row))
            curator, reviewer, extractor = agents
            RunSession(
                run,
                learning.source,
                learning.sink,
                curator,
                reviewer,
                extractor,
                context["trajectory_dir"],
                prompt_version_resolver=resolver,
                usage_recorder=recorder,
                usage=counter,
            ).run()
            if run_identity(run) not in _learn_failures(learning.sink, learn_id):
                break
        if stopped:
            break
    failures = _learn_failures(learning.sink, learn_id)
    if failures and not stopped and context["learning_stops"]:
        _raise_unfinished_learning(failures, len(examples))
    return learn_id


def _check_learning(learning, base, learn_id):
    read_errors = getattr(learning.sink, "completed_run_errors", None)
    if read_errors is None:
        raise ValueError("the learning sink cannot report learn run errors, so the learn guard cannot run")
    errors = read_errors(learn_id)
    failures = [error for error in errors if error and error.startswith(LEARNING_FAILED)]
    if not failures or len(failures) * FAILURE_DENOMINATOR < len(errors) * FAILURE_NUMERATOR:
        return
    if {skill.id for skill in learning.source.list_skills()} - {skill.id for skill in base.list_skills()}:
        return
    scope = "every learn run" if len(failures) == len(errors) else f"{len(failures)} of {len(errors)} learn runs"
    raise LearningFailed(
        f"skill extraction failed on {scope} ({failures[0]}); not freezing an empty library; {RECOVERY}"
    )


def _check_learning_health(summary):
    unreviewed = summary.get("unreviewed", 0)
    designs = len(summary["reviews"]) + unreviewed
    if (
        flags_for_arm(LEARN_ARM)[1]
        and unreviewed >= MIN_UNREVIEWED
        and unreviewed * 100 > designs * MAX_UNREVIEWED_PERCENT
    ):
        raise LearningFailed(
            f"the reviewer was unavailable for {unreviewed} of {designs} designs in the learn runs "
            f"({summary.get('reviewer_errors', 0)} failed review calls), over {MAX_UNREVIEWED_PERCENT}%; "
            f"those designs passed through unreviewed; {RECOVERY}"
        )
    errors = summary.get("curator_errors", 0)
    if errors >= MIN_CURATOR_ERRORS and errors * 100 > summary["candidates"] * MAX_CURATOR_ERROR_PERCENT:
        raise LearningFailed(
            f"the curator failed on {errors} of {summary['candidates']} candidate skills in the learn runs, "
            f"over {MAX_CURATOR_ERROR_PERCENT}%; {RECOVERY}"
        )


def _check_learning_yield(learning, base, learn_id):
    summary = learning.sink.learn_summary(learn_id)
    _check_learning_health(summary)
    gained = {skill.id for skill in learning.source.list_skills()} - {skill.id for skill in base.list_skills()}
    if not gained:
        raise LearningFailed(
            f"learning gained no skills: {summary['candidates']} candidates proposed, 0 approved; "
            f"the skill arms would equal the baseline; {RECOVERY}"
        )
    reviews = summary["reviews"]
    if not flags_for_arm(LEARN_ARM)[1] or len(reviews) < MIN_REVIEWS:
        return
    first = [review for review in reviews if review["attempt"] == 1]
    approved = sum(1 for review in first if review["approved"])
    if approved * 100 < len(first) * MAX_FIRST_APPROVAL_PERCENT:
        raise LearningFailed(
            f"the reviewer approved {approved} of {len(first)} first attempts ({len(reviews)} design reviews) "
            f"in the learn runs, under {MAX_FIRST_APPROVAL_PERCENT}%; the review gate is not discriminating; "
            f"{RECOVERY}"
        )


def _check_learn_outcome(learning, base, learn_id, learning_stops):
    _check_learning(learning, base, learn_id)
    if learning_stops:
        _check_learning_yield(learning, base, learn_id)


def _check_finished_learning(learning, base, learn_id, learn_examples, learning_stops=True):
    if learn_examples and len(learning.sink.completed_runs(learn_id)) >= len(learn_examples):
        _check_learn_outcome(learning, base, learn_id, learning_stops)


def _check_curation(spec, source, sink, model_row, examples, popper_kwargs, experiment_id, context):
    if not any(flags_for_arm(arm)[0] for arm in spec.arms):
        return
    curator = build_agents(popper_kwargs, True, False, False, uses_guided_extraction(model_row))[0]
    resolver, _ = session_wiring(source)
    unusable, errors = curate_evaluation(source, curator, sink, experiment_id, examples, resolver)
    if not context["learning_stops"]:
        return
    if errors:
        from cluster.common import RetryableStop

        _require_alive(context)
        hypothesis, reason = next(iter(errors.items()))
        raise RetryableStop(f"curation of the frozen library could not finish for '{hypothesis}': {reason}")
    if unusable:
        details = "; ".join(f"'{hypothesis}': {reason}" for hypothesis, reason in unusable.items())
        raise LearningFailed(
            f"no usable skill for {len(unusable)} evaluation hypotheses after curating the frozen library, "
            f"so the skill arms would equal the baseline: {details}; {RECOVERY}"
        )


def _freeze_phase(
    spec, learning, sink, model_row, examples, popper_kwargs, per_task, identity, context, after_freeze=None
):
    source = learning.freeze(identity["learn_experiment_id"])
    check_snapshot_isolation(source, {example["hypothesis"] for example in examples})
    data_sha256 = context["data_sha256"]
    experiment_id = experiment_id_for(spec, source.snapshot_id, per_task, data_sha256=data_sha256)
    extra = {"phase": "evaluate", **identity, "planned_runs": planned_counts(spec, examples)}
    _open_experiment(sink, spec, experiment_id, per_task, data_sha256=data_sha256, **extra)
    try:
        _check_curation(spec, source, sink, model_row, examples, popper_kwargs, experiment_id, context)
    finally:
        if after_freeze is not None:
            after_freeze()
    return source, experiment_id


def _run_one(run, spec, source, sink, agents, counter, context, resolver):
    flags = flags_for_arm(run.arm)
    if flags not in agents:
        agents[flags] = build_agents(run.popper_kwargs, flags[0], flags[1], False, uses_guided_extraction(run.model))
    curator, reviewer, extractor = agents[flags]
    arm_source = source_for_arm(run.arm, source, spec.permutation_seeds[run.replicate], run.popper_kwargs["domain"])
    return RunSession(
        run,
        arm_source,
        sink,
        curator,
        reviewer,
        extractor,
        context["trajectory_dir"],
        prompt_version_resolver=resolver,
        usage=counter,
    ).run()


def _evaluate_phase(
    spec, source, sink, model_row, examples, popper_kwargs, environment, experiment_id, counter, context, parallel=None
):
    resolver, _ = session_wiring(source)
    runs = expand(spec, model_row, examples, popper_kwargs, environment, experiment_id, source.snapshot_id)
    recover = getattr(parallel, "recover", None)
    if recover is not None:
        recover([run_identity(run) for run in runs])
    done = sink.completed_runs(experiment_id)
    stop_requested = context["stop_requested"]
    budget = context["budget"]
    if parallel is not None:
        pending = [key for key in map(run_identity, runs) if key not in done]
        parallel(
            pending,
            lambda key: budget is None or budget.may_start("evaluate", key[1]),
            stop_requested,
            context["alive"],
        )
        return
    agents = {}
    for run in runs:
        if run_identity(run) in done:
            continue
        if stop_requested is not None and stop_requested():
            break
        if budget is not None and not budget.may_start("evaluate", run.arm):
            break
        _require_alive(context)
        _run_one(run, spec, source, sink, agents, counter, context, resolver)


def _use_library(library, source, learning):
    if library is None:
        return source, learning
    if not hasattr(library, "snapshot_id"):
        raise ValueError("a supplied library must be a frozen snapshot")
    return library, None


def _plan(spec_path, model, source, environment, tasks, replicates, per_task, data_dir, test_examples_limit=None):
    if not hasattr(source, "snapshot_id"):
        raise ValueError("an experiment needs a frozen library snapshot")
    spec = apply_overrides(load_spec(spec_path), tasks, replicates)
    if model not in spec.models:
        raise ValueError(f"model {model} is not part of {spec.name}")
    check_prompt_versions(spec)
    model_row = _model_entry(source, model)
    check_environment(model_row, environment)
    data_dir = data_dir or default_data_dir()
    examples = build_examples(
        spec, source, data_dir, per_task, test_examples_limit=test_examples_limit, require_reference=True
    )
    if not examples:
        raise ValueError(f"{spec.name} has no examples for the selected test tasks")
    return spec, model_row, examples, data_dir


def run_single(
    spec_path,
    model,
    source,
    sink,
    environment,
    run_key,
    counter,
    port,
    replicates=None,
    per_task=None,
    data_dir=None,
    trajectory_dir=None,
    tasks=None,
):
    spec, model_row, examples, data_dir = _plan(
        spec_path, model, source, environment, tasks, replicates, per_task, data_dir
    )
    check_snapshot_isolation(source, {example["hypothesis"] for example in examples})
    experiment_id = experiment_id_for(spec, source.snapshot_id, per_task, data_sha256=recorded_data_sha256(data_dir))
    popper_kwargs = {**popper_kwargs_for(model_row, port), "plot_agent_architecture": False}
    key = tuple(run_key)
    runs = expand(spec, model_row, examples, popper_kwargs, environment, experiment_id, source.snapshot_id)
    run = next((candidate for candidate in runs if run_identity(candidate) == key), None)
    if run is None:
        raise ValueError("run key not found")
    resolver, _ = session_wiring(source)
    context = {"trajectory_dir": trajectory_dir or default_trajectory_dir()}
    _run_one(run, spec, source, sink, {}, counter, context, resolver)
    return experiment_id


def run_experiment(
    spec_path,
    model,
    source,
    sink,
    environment,
    tasks=None,
    replicates=None,
    per_task=None,
    data_dir=None,
    trajectory_dir=None,
    stop_requested=None,
    on_serving=None,
    learning=None,
    budget=None,
    library=None,
    log_dir=None,
    parallel=None,
    before_stop=None,
    after_freeze=None,
    test_examples_limit=None,
    learning_stops=True,
):
    spec, model_row, examples, data_dir = _plan(
        spec_path, model, source, environment, tasks, replicates, per_task, data_dir, test_examples_limit
    )
    source, learning = _use_library(library, source, learning)
    check_snapshot_isolation(source, {example["hypothesis"] for example in examples})
    learn_examples = []
    if learning is not None and spec.train_tasks:
        train = build_examples(spec, source, data_dir, per_task, spec.train_tasks, sampled=False)
        learn_examples = [example for example in train if not example["permuted"]]
        if not learn_examples:
            raise ValueError(f"{spec.name} has no examples for its train tasks")
    base_id = source.snapshot_id
    data_sha256 = recorded_data_sha256(data_dir)
    planned = planned_counts(spec, examples)
    if budget is not None:
        plan = {"evaluate": planned}
        if learn_examples:
            plan = {"learn": {LEARN_ARM: len(learn_examples)}, **plan}
        budget.begin(plan, spec_path, model_row)
    experiment_id = None
    if not learn_examples:
        experiment_id = experiment_id_for(spec, base_id, per_task, data_sha256=data_sha256)
        _open_experiment(sink, spec, experiment_id, per_task, planned_runs=planned, data_sha256=data_sha256)
    trajectory_dir = trajectory_dir or default_trajectory_dir()
    _check_finished_learning(
        learning,
        source,
        experiment_id_for(spec, base_id, per_task, "learn", data_sha256),
        learn_examples,
        learning_stops,
    )
    with serving_for(model_row, log_dir) as counter:
        failure = None
        try:
            if on_serving is not None:
                on_serving(counter, model_row)
            popper_kwargs = {**popper_kwargs_for(model_row, counter.port), "plot_agent_architecture": False}
            context = {
                "stop_requested": stop_requested,
                "trajectory_dir": trajectory_dir,
                "budget": budget,
                "counter": counter,
                "alive": _liveness(counter, model_row),
                "started": 0,
                "data_sha256": data_sha256,
                "learning_stops": learning_stops,
            }
            if learn_examples:
                learn_id = _learn_phase(
                    spec,
                    learning,
                    model_row,
                    learn_examples,
                    popper_kwargs,
                    environment,
                    base_id,
                    per_task,
                    counter,
                    context,
                )
                if (stop_requested is not None and stop_requested()) or (budget is not None and budget.exhausted):
                    return learn_id
                _check_learn_outcome(learning, source, learn_id, learning_stops)
                identity = {"base_snapshot_id": base_id, "learn_experiment_id": learn_id}
                source, experiment_id = _freeze_phase(
                    spec, learning, sink, model_row, examples, popper_kwargs, per_task, identity, context, after_freeze
                )
            _evaluate_phase(
                spec,
                source,
                sink,
                model_row,
                examples,
                popper_kwargs,
                environment,
                experiment_id,
                counter,
                context,
                parallel,
            )
        except BaseException as error:
            failure = error
            raise
        finally:
            if before_stop is not None:
                before_stop(failure)
    return experiment_id


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m popper_upgrade.eval.run_experiment")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", default="db")
    parser.add_argument("--sink", default="db")
    parser.add_argument("--environment", choices=("laptop", "cluster"), default="laptop")
    parser.add_argument("--tasks")
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--examples-per-task", type=int)
    parser.add_argument("--trajectory-dir")
    parser.add_argument("--snapshot-out")
    parser.add_argument("--learn", action="store_true")
    parser.add_argument("--library-from")
    return parser.parse_args(argv)


def _freeze_source(spec, conn, embedder, snapshot_out):
    from popper_upgrade.db.snapshot import SnapshotSkillSource, export_snapshot

    if spec == "db":
        path = Path(snapshot_out or default_snapshot_dir() / f"{uuid.uuid4()}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        export_snapshot(conn, path)
        return SnapshotSkillSource(path, embedder)
    if spec.startswith("snapshot:"):
        return SnapshotSkillSource(spec.removeprefix("snapshot:"), embedder)
    raise ValueError(f"unknown source {spec}")


def _build_sink(spec, conn, source, embedder):
    from popper_upgrade.db.bundle import BundleSink
    from popper_upgrade.db.runs_repo import RunRepository
    from popper_upgrade.db.skills_repo import SkillRepository

    if spec == "db":
        return RunRepository(conn, SkillRepository(conn, embedder))
    if spec.startswith("bundle:"):
        return BundleSink(spec.removeprefix("bundle:"), source)
    raise ValueError(f"unknown sink {spec}")


def main(argv=None):
    args = parse_args(argv)
    from popper_upgrade.db.snapshot import SnapshotSkillSource
    from popper_upgrade.skills.embedding import Embedder

    conn = None
    if "db" in (args.source, args.sink):
        from popper_upgrade.db.connection import connect

        conn = connect()
        conn.autocommit = True
    try:
        embedder = Embedder()
        source = _freeze_source(args.source, conn, embedder, args.snapshot_out)
        sink = _build_sink(args.sink, conn, source, embedder)
        learning = None
        library = None
        if args.library_from:
            if args.learn:
                raise ValueError("--library-from and --learn cannot be used together")
            library = SnapshotSkillSource(args.library_from, embedder)
        if args.learn:
            if conn is None or args.sink != "db":
                raise ValueError("--learn needs the database as source and sink")
            snapshot_dir = Path(args.snapshot_out).parent if args.snapshot_out else default_snapshot_dir()
            learning = db_learning(conn, embedder, sink, snapshot_dir)
        experiment_id = run_experiment(
            args.spec,
            args.model,
            source,
            sink,
            args.environment,
            tasks=args.tasks.split(",") if args.tasks else None,
            replicates=args.replicates,
            per_task=args.examples_per_task,
            trajectory_dir=args.trajectory_dir,
            learning=learning,
            library=library,
        )
    except ServerExited as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_SERVER_EXITED
    except (ValueError, KeyError, ServingError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if conn is not None:
            conn.close()
    print(f"experiment {experiment_id} snapshot {source.snapshot_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
