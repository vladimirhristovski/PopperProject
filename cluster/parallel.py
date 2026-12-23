import contextlib
import hashlib
import json
import os
import shutil
import signal
import sys
import tarfile
import tempfile
from pathlib import Path

from cluster import parts as parts_module
from cluster import store
from cluster.dispatch import PART_ID_LENGTH, Dispatcher, part_id
from cluster.memgate import MemoryGate
from popper_upgrade.db import bundle as bundle_module
from popper_upgrade.eval import learning as learning_module
from popper_upgrade.eval.run_experiment import EXIT_SERVER_EXITED
from popper_upgrade.serving import logs

RUN_TIMEOUT_ENV = "POPPER_RUN_TIMEOUT_H"
DEFAULT_RUN_TIMEOUT_H = 8
PARTS_DIR = "parts"
PULLED_DIR = "hf"
TRAJECTORIES = "trajectories"
SUFFIX = ".tar.gz"
TIMEOUT_MESSAGE = "run exceeded the wall-time cap"
ENDED_MESSAGE = "the worker ended before this run finished"
ERROR_LOG_TAIL_BYTES = 2048
UNREACHABLE_WARNING = (
    "WARNING: Hugging Face cannot be reached and this work directory holds no learned library, so runs that "
    "were already pushed online cannot be restored and may be redone."
)
MERGED = (
    bundle_module.EXPERIMENTS,
    bundle_module.RUN_SKILLS,
    bundle_module.DESIGN_REVIEWS,
    bundle_module.SKILL_DECISIONS,
    bundle_module.CANDIDATE_SKILLS,
    bundle_module.RUNS,
)
INHERITED = (bundle_module.MANIFEST, bundle_module.REGISTRY)
LEARN_FILES = (*MERGED, *INHERITED, learning_module.FROZEN_SNAPSHOT, learning_module.FREEZE_INFO)
HELD_SIGNALS = {signal.SIGTERM, signal.SIGINT}
UNREADABLE = (ValueError, KeyError, OSError, EOFError, tarfile.TarError)


@contextlib.contextmanager
def _deferred_signals():
    mask = getattr(signal, "pthread_sigmask", None)
    if mask is None:
        yield
        return
    previous = mask(signal.SIG_BLOCK, HELD_SIGNALS)
    try:
        yield
    finally:
        mask(signal.SIG_SETMASK, previous)


class ArchiveError(OSError):
    def __init__(self, path, reason, free_gib):
        self.path = Path(path)
        self.reason = reason
        self.free_gib = free_gib
        super().__init__(f"could not write the archive ({self.path}): {reason}; {free_gib:.1f} GiB free")


def _free_gib(directory):
    directory = Path(directory)
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    try:
        return shutil.disk_usage(directory).free / 1024**3
    except OSError:
        return 0.0


def write_archive(out_path, fill):
    out_path = Path(out_path)
    temp = out_path.with_name(out_path.name + ".tmp")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(temp, "w:gz") as tar:
            fill(tar)
        os.replace(temp, out_path)
    except BaseException as error:
        temp.unlink(missing_ok=True)
        if not isinstance(error, Exception):
            raise
        reason = error.strerror or str(error) if isinstance(error, OSError) else str(error)
        raise ArchiveError(out_path, reason or type(error).__name__, _free_gib(out_path.parent)) from error
    return out_path


def archive_part(part_dir, out_path):
    part_dir = Path(part_dir)
    return write_archive(out_path, lambda tar: tar.add(part_dir, arcname=part_dir.name))


def learn_archive(bundle, out_path):
    bundle = Path(bundle)

    def fill(tar):
        for name in LEARN_FILES:
            if (bundle / name).is_file():
                tar.add(bundle / name, arcname=name)

    return write_archive(out_path, fill)


def curation_archive(bundle):
    bundle = Path(bundle)
    rows = [row for row in store.read_lines(bundle / bundle_module.SKILL_DECISIONS) if parts_module.is_curation(row)]
    if not rows:
        return None
    digest = hashlib.sha256("\n".join(sorted(row["id"] for row in rows)).encode("utf-8")).hexdigest()
    stem = f"curation-{digest[:PART_ID_LENGTH]}"
    out_path = bundle / PARTS_DIR / f"{stem}{SUFFIX}"
    with tempfile.TemporaryDirectory(dir=bundle, prefix=".curation_") as scratch:
        decisions = Path(scratch) / bundle_module.SKILL_DECISIONS
        store.write_lines(decisions, rows)

        def fill(tar):
            tar.add(bundle / bundle_module.MANIFEST, arcname=f"{stem}/{bundle_module.MANIFEST}")
            tar.add(decisions, arcname=f"{stem}/{bundle_module.SKILL_DECISIONS}")

        return write_archive(out_path, fill)


def _count(runs, status):
    return sum(1 for row in runs.values() if row.get("status") == status)


def _settled(rows, held, directory, trajectories):
    for row in rows:
        before = held.get(row["id"])
        won = before is not None and before.get("status") == "completed" and row.get("status") != "completed"
        yield bundle_module._relocate_trajectory(before if won else row, directory, trajectories)


def _foreign_runs(directory, held, experiments):
    if experiments is None:
        return set()
    return {
        run_id
        for run_id, row in store.merged_runs(directory).items()
        if run_id not in held and row.get("experiment_id") not in experiments
    }


def _drop_foreign(scratch, foreign, experiments):
    print(f"warning: skipped {len(foreign)} rows of experiments this bundle does not know", file=sys.stderr)
    for name in (bundle_module.RUN_SKILLS, bundle_module.DESIGN_REVIEWS):
        rows = store.read_lines(scratch / name)
        store.write_lines(scratch / name, (row for row in rows if row.get("run_id") not in foreign))
    rows = store.read_lines(scratch / bundle_module.EXPERIMENTS)
    store.write_lines(scratch / bundle_module.EXPERIMENTS, (row for row in rows if row["id"] in experiments))


def merge_part(bundle, part, experiments=None):
    bundle = Path(bundle)
    bundle.mkdir(parents=True, exist_ok=True)
    held = store.merged_runs(bundle)
    scratch = Path(tempfile.mkdtemp(dir=bundle, prefix=".merge_"))
    try:
        with bundle_module._opened(part) as directory:
            sources = [bundle, directory] if (bundle / bundle_module.MANIFEST).is_file() else [directory]
            bundle_module.merge_parts(sources, scratch)
            foreign = _foreign_runs(directory, held, experiments)
            rows = (row for row in store.read_lines(scratch / bundle_module.RUNS) if row["id"] not in foreign)
            store.write_lines(scratch / bundle_module.RUNS, _settled(rows, held, directory, bundle / TRAJECTORIES))
            if foreign:
                _drop_foreign(scratch, foreign, experiments)
            for name in INHERITED:
                if (directory / name).is_file() and not (bundle / name).is_file():
                    shutil.copyfile(directory / name, bundle / name)
            with _deferred_signals():
                for name in MERGED:
                    os.replace(scratch / name, bundle / name)
            return _count(store.merged_runs(directory), "completed")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _part_ids(*directories):
    return {path.name.removesuffix(SUFFIX) for directory in directories for path in Path(directory).glob(f"*{SUFFIX}")}


def _merge_pulled(bundle, archive, experiments):
    try:
        merge_part(bundle, archive, experiments)
    except UNREADABLE as error:
        print(f"warning: skipped {Path(archive).name}: {error}", file=sys.stderr)
        Path(archive).unlink(missing_ok=True)
        return 0
    return 1


def _extract_learn(bundle, archive):
    try:
        bundle_module._safe_extract(archive, bundle)
    except UNREADABLE as error:
        print(f"warning: skipped {Path(archive).name}: {error}", file=sys.stderr)
        Path(archive).unlink(missing_ok=True)


def _frozen(bundle):
    return (Path(bundle) / learning_module.FREEZE_INFO).is_file()


def _pull(bundle, hf):
    pulled = bundle / PULLED_DIR
    if not _frozen(bundle):
        archive = hf.pull_learn(pulled)
        if archive is not None:
            bundle.mkdir(parents=True, exist_ok=True)
            _extract_learn(bundle, archive)
        if not _frozen(bundle):
            return 0
    known = {row["id"] for row in store.read_lines(bundle / bundle_module.EXPERIMENTS)}
    have = _part_ids(bundle / PARTS_DIR, pulled / hf.namespace / PARTS_DIR)
    return sum(_merge_pulled(bundle, archive, known) for archive in hf.pull_missing(have, pulled))


def restore(bundle, hf):
    bundle = Path(bundle)
    merged = 0
    if hf.enabled:
        if hf.reachable():
            merged = _pull(bundle, hf)
        elif not _frozen(bundle):
            print(UNREACHABLE_WARNING, file=sys.stderr)
    hf.enqueue_backlog(bundle / PARTS_DIR)
    return merged


def _discard(root, pid):
    shutil.rmtree(root / pid, ignore_errors=True)
    (root / f"{pid}.log").unlink(missing_ok=True)


def _settle(bundle, hf, root, key, part_dir, failure):
    pid = part_id(key)
    archive = None
    recorded = False
    try:
        if (part_dir / bundle_module.MANIFEST).is_file():
            store.repair_tails(part_dir)
            runs = store.merged_runs(part_dir)
            recorded = bool(runs)
            running = [run_id for run_id, row in runs.items() if row.get("status") == "running"]
            if _count(runs, "completed"):
                archive = archive_part(part_dir, root / f"{pid}{SUFFIX}")
            merge_part(bundle, part_dir)
            store.mark_runs_error(bundle, running, failure or ENDED_MESSAGE)
    except UNREADABLE as error:
        print(f"warning: the result of part {pid} could not be merged: {error}", file=sys.stderr)
        if archive is not None:
            archive.unlink(missing_ok=True)
        archive = None
        recorded = True
    shutil.rmtree(part_dir, ignore_errors=True)
    if archive is not None:
        hf.enqueue("parts", pid, archive)
    return recorded


def _recover(bundle, hf, root, key):
    pid = part_id(key)
    if (root / pid).exists():
        _settle(bundle, hf, root, key, root / pid, store.STALE_MESSAGE)
    archive = root / f"{pid}{SUFFIX}"
    if archive.is_file():
        hf.enqueue("parts", pid, archive)
    _discard(root, pid)


def _evaluate_experiment(bundle):
    rows = store.read_lines(Path(bundle) / store.EXPERIMENTS)
    ids = [row["id"] for row in rows if (row.get("spec") or {}).get("phase") != store.LEARN]
    return ids[-1] if ids else None


def _mark_outage(part_dir):
    path = Path(part_dir) / bundle_module.RUNS
    try:
        rows = store.read_lines(path)
    except UNREADABLE:
        return
    if not any(store.counts_as_attempt(row) for row in rows):
        return
    marked = [
        {**row, "error": f"{store.OUTAGE_MESSAGE}: {row.get('error')}"} if store.counts_as_attempt(row) else row
        for row in rows
    ]
    temp = path.with_name(path.name + ".tmp")
    store.write_lines(temp, marked)
    os.replace(temp, path)


def _lost_run(bundle, root, finished, outage=False):
    if finished.timed_out:
        message = TIMEOUT_MESSAGE
    else:
        tail = logs.read_tail(root / f"{part_id(finished.key)}.log", ERROR_LOG_TAIL_BYTES)
        message = (
            f"the worker exited with code {finished.returncode} before recording a run; "
            f"log tail: {tail.decode('utf-8', errors='replace').strip()}"
        )
        if outage:
            message = f"{store.OUTAGE_MESSAGE}: {message}"
    store.record_failed_run(bundle, finished.key, message, _evaluate_experiment(bundle))


def build_parallel(
    job,
    bundle,
    workdir,
    workers,
    hf,
    library_path,
    model_row,
    upstream_port,
    replicates=None,
    per_task=None,
    tasks=None,
    dispatcher_options=None,
    data_dir=None,
):
    bundle = Path(bundle).resolve()
    root = bundle / PARTS_DIR
    spec = (Path(job["dir"]) / job["spec"]).resolve()
    probes = {}
    timeout_s = float(os.environ.get(RUN_TIMEOUT_ENV, DEFAULT_RUN_TIMEOUT_H)) * 3600
    library = Path(library_path).resolve()
    data_dir = None if data_dir is None else Path(data_dir).resolve()

    def command_for(key, part_dir, log_path):
        command = [
            sys.executable,
            "-m",
            "cluster.worker",
            "--spec",
            str(spec),
            "--model",
            model_row["name"],
            "--library",
            str(library),
            "--part-dir",
            str(Path(part_dir).resolve()),
            "--run-key",
            json.dumps(list(key)),
            "--upstream-port",
            str(upstream_port() if callable(upstream_port) else upstream_port),
            "--environment",
            "cluster",
            "--log",
            str(Path(log_path).resolve()),
        ]
        for flag, value in (("--replicates", replicates), ("--examples-per-task", per_task)):
            if value is not None:
                command += [flag, str(value)]
        if tasks:
            command += ["--tasks", ",".join(tasks)]
        if data_dir is not None:
            command += ["--data-dir", str(data_dir)]
        return command

    def unfinished(finished):
        if finished.returncode:
            return True
        try:
            rows = store.merged_runs(finished.part_dir).values()
        except UNREADABLE:
            return True
        return not rows or any(row.get("status") != "completed" for row in rows)

    def server_gone(finished):
        if finished.timed_out:
            return False
        if finished.returncode == EXIT_SERVER_EXITED:
            return True
        alive = probes.get("alive")
        return alive is not None and unfinished(finished) and not alive()

    def on_finished(finished):
        failure = TIMEOUT_MESSAGE if finished.timed_out else None
        if failure is None and finished.returncode:
            failure = f"the worker exited with code {finished.returncode}"
        outage = server_gone(finished)
        if outage:
            failure = store.OUTAGE_MESSAGE
            _mark_outage(finished.part_dir)
        if not _settle(bundle, hf, root, finished.key, finished.part_dir, failure):
            _lost_run(bundle, root, finished, outage)

    def recover(keys):
        for key in keys:
            if (root / part_id(key)).exists():
                _recover(bundle, hf, root, key)

    def parallel(pending, may_start, stop_requested, alive):
        probes["alive"] = alive
        keys = [tuple(key) for key in pending]
        for key in keys:
            _recover(bundle, hf, root, key)
        dispatcher = Dispatcher(
            workers,
            command_for,
            on_finished,
            root=root,
            **{"run_timeout_s": timeout_s, "gate": MemoryGate(), **(dispatcher_options or {})},
        )
        try:
            return dispatcher.run(keys, may_start, stop_requested, alive)
        finally:
            for key in keys:
                if (root / part_id(key)).exists():
                    _settle(bundle, hf, root, key, root / part_id(key), store.STALE_MESSAGE)

    parallel.recover = recover
    return parallel
