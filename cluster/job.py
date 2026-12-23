import argparse
import contextlib
import errno
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

from cluster import canary as canary_module
from cluster import judge_canary, phase0, store
from cluster import parts as parts_module
from cluster import preflight as preflight_module
from cluster.budget import Budget, resolve_max_hours
from cluster.common import Interrupted, _signals, load_baseline, run_experiment_job
from cluster.discover import apply_hf_home, find_token
from cluster.hfstore import AUTH, LEDGER, REQUIRE_HF_ENV, HfStore
from cluster.parallel import (
    PARTS_DIR,
    ArchiveError,
    build_parallel,
    curation_archive,
    learn_archive,
    restore,
    write_archive,
)
from cluster.resourcelog import RESOURCE_LOG, ResourceLog
from cluster.resources import DEFAULT_WORKERS, plan_workers, render_sbatch
from cluster.selftest import SelfTestFailed, parallel_probe
from popper_upgrade.answers.generate import GenerationError
from popper_upgrade.answers.items import load_items, write_atomic
from popper_upgrade.eval.report import report_from_bundle, write_report
from popper_upgrade.eval.run_experiment import EXIT_SERVER_EXITED
from popper_upgrade.models import ServingError
from popper_upgrade.serving import logs
from popper_upgrade.serving.gpu import GpuBusy

JOBS_DIR = Path(os.environ.get("POPPER_JOBS_DIR", Path(__file__).resolve().parent / "jobs"))
GIT_SHA_FILE = Path(__file__).resolve().parent / "GIT_SHA"
SBATCH_TEMPLATE = Path(__file__).resolve().parent / "sbatch_template.sh"
OPERATOR = "Vladimir"
MAX_LISTED_JOBS = 6
INTERRUPT_FLUSH_S = 10
FINAL_FLUSH_S = 120
STOP_FLUSH_S = 90
MAX_RETRIES = 3
RETRIES_FILE = "retries.json"
INTERRUPT_CODES = (128 + signal.SIGTERM, 128 + signal.SIGINT)
GENERATED_COPY_DIR = "generated"
FAILURE_REPORT = "failure.json"
LEARN_ARCHIVE = "learn.tar.gz"
DONE_MARKER = "done.marker"
FAILED_MARKER = "failed.marker"
BUNDLE_DIR = store.BUNDLE_DIR
LOCK_FILE = ".job.lock"
LOCK_POLL_S = 15.0
LOCK_BUSY = (errno.EAGAIN, errno.EACCES)
WORKER_LOG_TAIL_BYTES = 20 * 1024
WORKER_LOGS_DIR = Path("logs") / "workers"
SMOKE_TEST_EXAMPLES = 1
SMOKE_JOB_DIR = "smoke_job"
SMOKE_ARMS = ["baseline", "skills"]
SMOKE_WORKERS = 2
FAKE_SMOKE_NOTE = (
    "the fake backend records runs without completing them, so recorded runs (completed or error) are accepted "
    "and the Hugging Face steps are skipped."
)
NO_TOKEN_SMOKE_NOTE = (
    "HF steps skipped: no Hugging Face upload token (set HF_UPLOAD_TOKEN or put hf_upload_token.txt in the work "
    "directory); the restore step was not tested."
)
DATA_RECORDS = {"manifest.json": "data_manifest.json", "reference.json": "data_reference.json"}
ARCHIVE_SUFFIX = ".tar.gz"
FLUSH_FAILED_LINE = (
    "Everything finished, but the results could not be uploaded to Hugging Face in time; the next submission "
    "uploads them and then finishes."
)
RETRY_LINE = "The GPU has too little free memory right now; the next submission will retry."
DOWNLOAD_RETRY_LINE = "The model could not be downloaded right now; the next submission will retry."
SERVER_RETRY_LINE = "The model server stopped or could not start; the next submission will retry."
SERVER_LOST_REASON = "the model server stopped before the runs of this submission could finish"
JUDGE_RETRY_LINE = "The model could not answer the judge checks right now; the next submission will retry."
RETRY_LINES = {"memory": RETRY_LINE, "download": DOWNLOAD_RETRY_LINE}
NO_TOKEN_WARNING = (
    "WARNING: no Hugging Face upload token was found (set HF_UPLOAD_TOKEN or put hf_upload_token.txt in the work "
    "directory), so results are NOT backed up online and stay on this machine only."
)


class JobError(Exception):
    pass


def _log(line):
    print(line, file=sys.stderr, flush=True)


def list_jobs():
    if not JOBS_DIR.is_dir():
        return []
    return sorted(path.name for path in JOBS_DIR.iterdir() if (path / "job.json").is_file())


def load_job(name):
    candidates = [JOBS_DIR / name, Path(name)]
    path = next((candidate for candidate in candidates if (candidate / "job.json").is_file()), None)
    if path is None:
        raise JobError(f"there is no job called {name}")
    job = json.loads((path / "job.json").read_text(encoding="utf-8"))
    return {**job, "dir": str(path.resolve())}


def _sif_path():
    for name in ("APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"):
        path = os.environ.get(name)
        if path and Path(path).is_file():
            return Path(path)
    return None


class _SifHash:
    def __init__(self):
        self.path = _sif_path()
        self.value = None
        self._thread = None
        if self.path is not None:
            self._thread = threading.Thread(target=self._compute, daemon=True)
            self._thread.start()

    def _compute(self):
        digest = hashlib.sha256()
        try:
            with self.path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 24), b""):
                    digest.update(chunk)
        except OSError:
            return
        self.value = digest.hexdigest()

    def result(self):
        if self._thread is not None:
            self._thread.join()
        return self.value


def _popper_commit():
    try:
        text = importlib.metadata.distribution("popper_agent").read_text("direct_url.json")
        return json.loads(text)["vcs_info"]["commit_id"]
    except Exception:
        return None


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _vllm_version():
    python = os.environ.get("POPPER_VLLM_PYTHON")
    if not python:
        return _package_version("vllm")
    try:
        out = subprocess.run(
            [python, "-c", "import importlib.metadata as m; print(m.version('vllm'))"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _model_revision(served_model_id, pinned=None):
    if pinned:
        return pinned
    ref = preflight_module.hf_home() / "hub" / f"models--{served_model_id.replace('/', '--')}" / "refs" / "main"
    try:
        return ref.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _gpu():
    try:
        name, vram_gb = preflight_module._gpu_query()
    except Exception:
        return None
    return {"name": name, "vram_gb": round(vram_gb, 1)}


def build_manifest(base, job, runs, sif, exit_code, extra=None):
    completed = [run for run in runs if run.get("status") == "completed"]
    row = next((m for m in preflight_module.read_snapshot(job)["models"] if m["name"] == job["model"]), None)
    served = row["served_model_id"] if row else job["model"]
    return {
        **base,
        "job": job["name"],
        "model": job["model"],
        "finished_at": store.now().isoformat(),
        "exit_code": exit_code,
        "sif_path": str(sif.path) if sif.path else None,
        "sif_sha256": sif.result(),
        "popper_sha": _popper_commit(),
        "vllm_version": _vllm_version(),
        "gpu": _gpu(),
        "model_revision": _model_revision(served, row.get("revision") if row else None),
        "n_runs": len(runs),
        "n_completed": len(completed),
        "n_errors": sum(1 for run in runs if run.get("status") == "error"),
        "runs_without_tokens": sum(1 for run in completed if run.get("tokens_in") is None),
        **(extra or {}),
    }


@dataclass
class Packed:
    archive: Path | None
    runs: list
    part: int
    progress: dict
    complete: bool
    abandoned: int = 0


def _abandoned_entry(row):
    keys = ("id", "model_name", "arm", "task", "hypothesis", "replicate", "permuted", "error")
    return {key: row.get(key) for key in keys}


def _frozen_snapshot_id(bundle):
    path = Path(bundle) / parts_module.FREEZE_INFO
    return json.loads(path.read_text(encoding="utf-8")).get("snapshot_id") if path.exists() else None


def _library_snapshot_id(job):
    if not job.get("library_from"):
        return None
    path = Path(job["dir"]) / job["library_from"]
    return json.loads(path.read_text(encoding="utf-8")).get("snapshot_id")


def _stage_worker_logs(workdir, stage):
    parts = workdir / BUNDLE_DIR / PARTS_DIR
    for log in sorted(parts.glob("*.log")):
        if (parts / f"{log.stem}{ARCHIVE_SUFFIX}").exists():
            continue
        target = stage / WORKER_LOGS_DIR
        target.mkdir(parents=True, exist_ok=True)
        logs.copy_tail(log, target / log.name, WORKER_LOG_TAIL_BYTES)


def _stage_generated(workdir, stage):
    source = phase0.generated_dir(workdir)
    target = stage / GENERATED_COPY_DIR
    for name in phase0.DATA_FILES:
        if (source / name).is_file():
            target.mkdir(exist_ok=True)
            shutil.copyfile(source / name, target / name)


def _stage_diagnostics(workdir, stage):
    for name in ("preflight.json", RESOURCE_LOG, judge_canary.REPORT):
        if (workdir / name).exists():
            shutil.copyfile(workdir / name, stage / name)
    for name, target in DATA_RECORDS.items():
        if (phase0.generated_dir(workdir) / name).exists():
            shutil.copyfile(phase0.generated_dir(workdir) / name, stage / target)
    for name in (logs.VLLM_LOG, logs.PROXY_LOG):
        logs.copy_tail(workdir / name, stage / name)
    _stage_worker_logs(workdir, stage)


def pack_archive(bundle, workdir, job, sif, exit_code, budget):
    workdir = Path(workdir)
    store.close_stale_runs(bundle)
    if not store.final_runs(bundle):
        return None
    previous = parts_module.read_parts(workdir)
    number = max((part["part"] for part in previous), default=0) + 1
    stem = f"popper_results_{job['name']}_part{number:02d}_{store.now().strftime('%Y%m%dT%H%M%SZ')}"
    scratch = Path(tempfile.mkdtemp(dir=workdir, prefix=".stage_"))
    stage = scratch / stem
    try:
        runs, candidate_ids = parts_module.stage_part(bundle, stage, previous)
        shipped_runs = [row["id"] for row in store.read_lines(stage / store.RUNS)]
        progress = budget.progress()
        complete = bool(progress) and progress["total"] > 0 and progress["done"] >= progress["total"]
        if previous and not runs and not complete:
            return Packed(None, [], number, progress, complete)
        parts_module.stage_cumulative(bundle, scratch / "view")
        write_report(report_from_bundle(scratch / "view"), stage)
        manifest = json.loads((stage / parts_module.MANIFEST).read_text(encoding="utf-8"))
        abandoned = store.abandoned_runs(bundle)
        extra = {
            "part": number,
            "progress": progress,
            "complete": complete,
            "max_hours": budget.max_hours,
            "budget_reached": budget.exhausted,
            "frozen_snapshot_id": _frozen_snapshot_id(bundle) or _library_snapshot_id(job),
            "abandoned_runs": [_abandoned_entry(row) for row in abandoned],
        }
        manifest = build_manifest(manifest, job, runs, sif, exit_code, extra)
        (stage / parts_module.MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _stage_diagnostics(workdir, stage)
        archive = write_archive(workdir / f"{stem}.tar.gz", lambda tar: tar.add(stage, arcname=stem))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    record = {
        "part": number,
        "name": archive.name,
        "created_at": store.now().isoformat(),
        "runs": shipped_runs,
        "candidates": candidate_ids,
    }
    parts_module.write_parts(workdir, [*previous, record])
    return Packed(archive, runs, number, progress, complete, len(abandoned))


def pack_diagnostics(workdir, job, sif, exit_code, budget, data=False, failure=None):
    workdir = Path(workdir)
    stem = f"popper_diagnostics_{job['name']}_{store.now().strftime('%Y%m%dT%H%M%SZ')}"
    scratch = Path(tempfile.mkdtemp(dir=workdir, prefix=".stage_"))
    stage = scratch / stem
    stage.mkdir()
    try:
        last_error = logs.last_error_line(logs.read_tail(workdir / logs.VLLM_LOG).decode("utf-8", errors="replace"))
        extra = {"diagnostics_only": True, "max_hours": budget.max_hours, "last_vllm_log_error": last_error}
        manifest = build_manifest({}, job, [], sif, exit_code, extra)
        (stage / parts_module.MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _stage_diagnostics(workdir, stage)
        if data:
            _stage_generated(workdir, stage)
        if failure is not None:
            (stage / FAILURE_REPORT).write_text(json.dumps(failure, indent=2, default=str), encoding="utf-8")
        archive = write_archive(workdir / f"{stem}.tar.gz", lambda tar: tar.add(stage, arcname=stem))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return archive


def diagnostics_message(archive, workdir):
    lines = ["No run was recorded, so there are no results to send."]
    base = Path(workdir).resolve()
    present = [str(base / name) for name in (logs.VLLM_LOG, logs.PROXY_LOG) if (base / name).exists()]
    if present:
        lines.append("The model server logs are in: " + ", ".join(present))
    lines.append(f"Please send this file to {OPERATOR}: {Path(archive).resolve()}")
    return lines


def _failed_checks(result):
    return [check for check in result["checks"] if not check["ok"] and not check["detail"].startswith("not tried")]


def _retryable_refusal(result):
    failed = _failed_checks(result)
    return bool(failed) and all(check.get("retryable") for check in failed)


def preflight_message(result, workdir):
    failed = _failed_checks(result)
    lines = ["The machine check failed, so nothing was run."]
    lines += [f"- {check['name']}: {check['detail']}" for check in failed[:5]]
    lines.append(f"Please send this file to {OPERATOR}: {Path(workdir).resolve() / 'preflight.json'}")
    return lines


def _progress_line(progress):
    phases = []
    for phase, entry in progress["phases"].items():
        arms = ", ".join(f"{arm} {item['done']}/{item['total']}" for arm, item in entry["arms"].items())
        phases.append(f"{phase} {entry['done']}/{entry['total']} ({arms})")
    return f"Progress so far: {progress['done']} of {progress['total']} runs: " + "; ".join(phases) + "."


def finish_message(packed, exit_code, budget, hf=None):
    runs = packed.runs
    completed = sum(1 for run in runs if run.get("status") == "completed")
    errors = sum(1 for run in runs if run.get("status") == "error")
    tonight = f"Part {packed.part}: {len(runs)} runs tonight ({completed} completed, {errors} ended in an error)."
    send = f"Please send this file to {OPERATOR}: {packed.archive.resolve()}"
    if exit_code != 0:
        lines = [
            f"The job was stopped early (exit code {exit_code}) after {len(runs)} runs tonight.",
            "Progress is saved: run the same command again in this directory to continue.",
        ]
    elif packed.complete:
        lines = [tonight, "Everything is finished."]
        send = f"ALL DONE — send this file to {OPERATOR}: {packed.archive.resolve()}"
    elif budget.exhausted:
        lines = [
            tonight,
            f"The {budget.max_hours:g}-hour limit was reached (budget reached): no new run was started,",
            "and none was cut off.",
        ]
    else:
        lines = [tonight, "Every run was tried, but some did not complete; they will be tried again next time."]
    if completed == 0 and runs and not packed.complete:
        lines.append("No run completed successfully; the file is still needed to find out why.")
    if packed.abandoned:
        lines.append(
            f"{packed.abandoned} runs failed {store.MAX_ATTEMPTS} times and were given up; they count as finished "
            "and are listed in the manifest."
        )
    if packed.progress:
        lines.append(_progress_line(packed.progress))
    if not packed.complete and exit_code == 0:
        lines.append("Run the same command again in this directory to continue.")
    if hf is not None and not hf.enabled:
        lines.append(NO_TOKEN_WARNING)
    lines.append(send)
    return lines


def _pick_job(name):
    if name is not None:
        return load_job(name)
    names = list_jobs()
    if len(names) == 1:
        return load_job(names[0])
    if not names:
        raise JobError("this image contains no job")
    shown = names[:MAX_LISTED_JOBS]
    more = [f"... and {len(names) - len(shown)} more"] if len(names) > len(shown) else []
    intro = "Several jobs are available. Run the command again with one of these names:"
    raise JobError("\n".join([intro, *shown, *more]))


def _run_preflight(job, workdir, workers):
    with _signals() as guard:
        guard.active = True
        try:
            return preflight_module.run_preflight(job, workdir, workers), None
        except Interrupted:
            return None, 128 + guard.signum


def _mark_failed(workdir, reason):
    (Path(workdir) / FAILED_MARKER).write_text(f"{store.now().isoformat()} {reason}\n", encoding="utf-8")


def _read_retries(workdir):
    try:
        counts = json.loads((Path(workdir) / RETRIES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return counts if isinstance(counts, dict) else {}


def _clear_retries(workdir, *causes):
    counts = _read_retries(workdir)
    remaining = {cause: count for cause, count in counts.items() if causes and cause not in causes}
    if remaining == counts:
        return
    path = Path(workdir) / RETRIES_FILE
    if remaining:
        write_atomic(path, json.dumps(remaining, indent=2))
    else:
        path.unlink(missing_ok=True)


def _retry_or_fail(workdir, cause, reason):
    counts = _read_retries(workdir)
    count = counts.get(cause, 0) + 1
    if count >= MAX_RETRIES:
        _clear_retries(workdir, cause)
        _mark_failed(workdir, f"{reason}; this stopped {count} submissions in a row")
        print(f"This stopped {count} submissions in a row, so no further automatic retry: {reason}.")
        return 1
    write_atomic(Path(workdir) / RETRIES_FILE, json.dumps({**counts, cause: count}, indent=2))
    return 1


def _gate_skipped(job, workdir):
    problem = preflight_module.prefetch_model(job)
    if problem is None:
        _clear_retries(workdir, "preflight")
        return None
    print(f"The model could not be downloaded, so nothing was run: {problem}")
    if getattr(problem, "retryable", False):
        print(DOWNLOAD_RETRY_LINE)
        return _retry_or_fail(workdir, "preflight", "the model could not be downloaded")
    _mark_failed(workdir, "the model could not be downloaded")
    return 1


def _gate(job, workdir, skip_preflight, workers):
    if skip_preflight:
        return _gate_skipped(job, workdir)
    result, interrupted = _run_preflight(job, workdir, workers)
    if interrupted is not None:
        print("Stopped while checking the machine; nothing was run.")
        return interrupted
    if result["ok"]:
        _clear_retries(workdir, "preflight")
        return None
    lines = preflight_message(result, workdir)
    if _retryable_refusal(result):
        names = {check["name"] for check in _failed_checks(result)}
        notes = [line for name, line in RETRY_LINES.items() if name in names] or [RETRY_LINE]
        print("\n".join([*lines, *notes]))
        return _retry_or_fail(workdir, "preflight", "the machine check kept failing for a temporary reason")
    print("\n".join(lines))
    _mark_failed(workdir, "the machine check failed")
    return 1


def _apply_git_sha(job):
    if GIT_SHA_FILE.is_file():
        os.environ.setdefault("POPPER_GIT_SHA", GIT_SHA_FILE.read_text(encoding="utf-8").strip())
    os.environ.setdefault("POPPER_GIT_SHA", job.get("git_sha") or "unknown")


def _hf_store(job, workdir, quiet=False):
    namespace = job.get("hf_namespace") or preflight_module.read_snapshot(job)["snapshot_id"]
    token, _ = find_token(workdir, log=(lambda line: None) if quiet else _log)
    hf = HfStore(workdir, namespace, token=token)
    if not hf.enabled and not quiet:
        print(NO_TOKEN_WARNING)
    return hf


def _hf_probe(hf, workdir):
    ok, detail, kind = hf.probe_write()
    _log(f"HF write probe: {detail}" if ok else f"HF write probe failed: {detail}")
    if ok or (kind != AUTH and os.environ.get(REQUIRE_HF_ENV) != "1"):
        return True
    print(f"The Hugging Face write check failed, so nothing was run: {detail}")
    _mark_failed(workdir, "the Hugging Face write check failed")
    return False


def _serving_hook(workdir, plan, upstream, canary=None):
    def hook(counter, model):
        upstream.update(port=counter.upstream_port)
        if plan.workers > 1:
            try:
                parallel_probe(counter.upstream_port, model["served_model_id"])
            except SelfTestFailed:
                _mark_failed(workdir, "the parallel probe failed")
                raise
        if canary is not None:
            canary(counter, model)

    return hook


def _canary_hook(job, workdir, bundle):
    if job.get("library_from") or (Path(bundle) / parts_module.FREEZE_INFO).exists():
        return None

    def run(counter, model):
        judge_canary.check_judges(workdir, model, getattr(counter, "port", None), _fake_backend(), say=print)
        _clear_retries(workdir, "judge")

    return run


def _data_dir(job, workdir):
    if phase0.answering_rows(preflight_module.read_snapshot(job)["models"]):
        return phase0.generated_dir(workdir)
    return None


def _partial_count(directory):
    return sum(
        sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        for path in (Path(directory) / "partial").glob("*.jsonl")
    )


def _phase0_retryable(error):
    return isinstance(error, (phase0.RetryableDownload, GpuBusy))


def _phase0_failure(workdir, error, before, unexpected=False):
    detail = f"{type(error).__name__}: {error}" if unexpected else str(error)
    print(f"ERROR: data generation stopped: {detail}")
    if unexpected:
        traceback.print_exception(error, file=sys.stderr)
    if _partial_count(phase0.generated_dir(workdir)) > before:
        _clear_retries(workdir, "phase0")
        return 1
    reason = f"data generation made no progress: {detail}"
    if unexpected or _phase0_retryable(error):
        return _retry_or_fail(workdir, "phase0", reason)
    _mark_failed(workdir, reason)
    return 1


def _rejection_note(workdir):
    if not phase0.generated_dir(workdir).exists():
        return None, ""
    target = phase0.rejected_path(workdir)
    note = (
        f"The rejected data was moved to {target} and is kept for diagnosis; delete {FAILED_MARKER} and submit "
        "again to regenerate it."
    )
    return target, note


def _set_aside(workdir, target):
    try:
        phase0.set_aside(workdir, target)
    except OSError as error:
        print(
            f"WARNING: could not move the rejected data to {target} ({error}); move {phase0.generated_dir(workdir)} "
            "aside by hand before submitting again."
        )


def _prepare_data(job, workdir, hf, budget, sif):
    rows = phase0.answering_rows(preflight_module.read_snapshot(job)["models"])
    if not rows:
        return None
    config, _ = load_baseline()
    items = load_items(Path(config.DATA_DIR) / "items")
    if _fake_backend():
        items = phase0.thin_items(items)
    served = preflight_module.model_row(job)["served_model_id"]
    before = _partial_count(phase0.generated_dir(workdir))
    stop = None
    rejected = None
    with _signals() as guard:
        guard.active = True
        try:
            phase0.prepare_data(items, rows, workdir, hf, budget, keep={served}, say=_log)
        except Interrupted:
            return 128 + guard.signum
        except phase0.Phase0Stopped as e:
            _clear_retries(workdir, "phase0")
            print(f"Stopped: {e}.")
            return 0
        except phase0.Phase0Failed as e:
            rejected, note = _rejection_note(workdir)
            lines = [f"ERROR: {e}", "The generated data was not accepted, so nothing was run.", note]
            print("\n".join(line for line in lines if line))
            _mark_failed(workdir, f"{e}; {note}" if note else str(e))
            stop = (1, {"data": True, "failure": {"reason": str(e), "failures": e.failures, "metrics": e.metrics}})
        except (ServingError, GenerationError, OSError, GpuBusy) as e:
            stop = (_phase0_failure(workdir, e, before), {"failure": {"reason": str(e)}})
        except Exception as e:
            stop = (_phase0_failure(workdir, e, before, True), {"failure": {"reason": f"{type(e).__name__}: {e}"}})
        finally:
            guard.active = False
    if stop is None:
        _clear_retries(workdir, "phase0")
        return None
    code, options = stop
    _stop_diagnostics(job, workdir, sif, code, budget, hf, **options)
    if rejected is not None:
        _set_aside(workdir, rejected)
    return code


def _ship(hf, packed):
    hf.enqueue("archives", packed.archive.name.removesuffix(ARCHIVE_SUFFIX), packed.archive)


def _ship_learning(hf, bundle, workdir):
    if hf.enabled:
        hf.enqueue("learn", "learn", learn_archive(bundle, Path(workdir) / LEARN_ARCHIVE))
        decisions = curation_archive(bundle)
        if decisions is not None:
            hf.enqueue("parts", decisions.name.removesuffix(ARCHIVE_SUFFIX), decisions)


def _parallel_for(job, bundle, workdir, plan, hf, replicates, per_task, upstream=None):
    if plan.workers <= 1:
        return None
    row = preflight_module.model_row(job)
    upstream = {} if upstream is None else upstream
    frozen = bundle / parts_module.FROZEN_SNAPSHOT
    library = Path(job["dir"]) / job["library_from"] if job.get("library_from") else frozen
    return build_parallel(
        job,
        bundle,
        workdir,
        plan.workers,
        hf,
        library,
        row,
        lambda: upstream.get("port") or row["port"] + 1,
        replicates=replicates,
        per_task=per_task,
        data_dir=_data_dir(job, workdir),
    )


def _completed(bundle):
    return sum(1 for row in store.final_runs(bundle) if row.get("status") == "completed")


def _standing(bundle):
    return _completed(bundle) + store.attempt_count(bundle)


def _server_loss(bundle, outages_before, code, reason):
    if reason:
        return reason
    if code == EXIT_SERVER_EXITED or store.outage_count(bundle) > outages_before:
        return SERVER_LOST_REASON
    return None


def _record_outcome(workdir, bundle, before, attempted, stopped=False, interrupted=False, server=None):
    if stopped:
        return
    if _standing(bundle) > before:
        (Path(workdir) / FAILED_MARKER).unlink(missing_ok=True)
        _clear_retries(workdir)
    elif attempted and not interrupted and server:
        _retry_or_fail(workdir, "server", f"the submission completed no new run because of the model server: {server}")
        if not (Path(workdir) / FAILED_MARKER).exists():
            print(SERVER_RETRY_LINE)
    elif attempted and not interrupted:
        _mark_failed(workdir, "the submission completed no new run")


def _archive_outcome(workdir, bundle, before, code, stopped=False, server=None):
    _record_outcome(workdir, bundle, before, True, stopped, code in INTERRUPT_CODES, server)
    return code if _standing(bundle) > before else code or 1


def _archive_failed(error, bundle):
    print(
        f"could not write the archive ({error.path}): {error.reason}; {error.free_gib:.1f} GiB free; "
        f"the bundle in {bundle} is intact and the next submission resumes from it"
    )


def _ship_diagnostics(hf, archive):
    hf.enqueue("diagnostics", archive.name.removesuffix(ARCHIVE_SUFFIX), archive)
    if not hf.flush(timeout=STOP_FLUSH_S):
        _log(f"{archive.name} was not uploaded in time; the next submission uploads it")


def _stop_diagnostics(job, workdir, sif, code, budget, hf, **options):
    if not hf.enabled:
        return None
    try:
        archive = pack_diagnostics(workdir, job, sif, code, budget, **options)
    except ArchiveError as error:
        _log(f"could not write the diagnostics archive: {error}")
        return None
    _ship_diagnostics(hf, archive)
    return archive


def _early_diagnostics(job, workdir, sif, code, budget):
    hf = _hf_store(job, workdir, quiet=True)
    try:
        _stop_diagnostics(job, workdir, sif, code, budget, hf)
    finally:
        hf.close()


def _nothing_packed(job, workdir, bundle, budget, sif, code, hf):
    if budget.exhausted:
        print(f"The {budget.max_hours:g}-hour limit is too short to start even one run, so nothing was run.")
        return code or 1
    try:
        archive = pack_diagnostics(workdir, job, sif, code, budget)
    except ArchiveError as error:
        _archive_failed(error, bundle)
        return code or 1
    _ship_diagnostics(hf, archive)
    print("\n".join(diagnostics_message(archive, workdir)))
    return code or 1


def _nothing_new(job, workdir, bundle, budget, sif, code, hf):
    print("No new run was recorded in this submission, so no new results file was written.")
    if (workdir / FAILED_MARKER).exists():
        try:
            archive = pack_diagnostics(workdir, job, sif, code or 1, budget)
        except ArchiveError as error:
            _archive_failed(error, bundle)
            return code or 1
        _ship_diagnostics(hf, archive)
        print(f"Please send this file to {OPERATOR}: {archive.resolve()}")
    hf.flush(timeout=STOP_FLUSH_S)
    return code or 1


def _final_flush(workdir, bundle, hf, packed):
    hf.enqueue_backlog(bundle / PARTS_DIR)
    flushed = hf.flush(timeout=FINAL_FLUSH_S)
    if not packed.complete:
        return 0
    if not flushed:
        print(FLUSH_FAILED_LINE)
        return _retry_or_fail(workdir, "flush", "the results could not be uploaded to Hugging Face")
    _clear_retries(workdir, "flush")
    (Path(workdir) / DONE_MARKER).write_text(store.now().isoformat(), encoding="utf-8")
    return 0


def _experiment_sha(row):
    return (row.get("spec") or {}).get("data_sha256")


def _stale_data(job, workdir, bundle):
    if _data_dir(job, workdir) is None:
        return None
    experiments = store.read_lines(Path(bundle) / store.EXPERIMENTS)
    current = phase0.recorded_sha(phase0.generated_dir(workdir))
    stale = [row for row in experiments if not _experiment_sha(row) or _experiment_sha(row) != current]
    if not stale:
        return None
    shown = (current or "none")[:12]
    return (
        f"this work directory already holds {len(stale)} of {len(experiments)} experiments that were not run on "
        f"the current generated data (sha256 {shown}) or carry no data hash; use a new empty folder for this job "
        "instead of resuming it"
    )


def _data_stage(job, workdir, bundle, budget, sif, hf):
    code = _prepare_data(job, workdir, hf, budget, sif)
    if code is not None:
        return code
    stale = _stale_data(job, workdir, bundle)
    if stale is None:
        return None
    print(f"ERROR: {stale}.")
    _mark_failed(workdir, stale)
    _stop_diagnostics(job, workdir, sif, 1, budget, hf, failure={"reason": stale})
    return 1


def _execute(job, workdir, bundle, budget, sif, hf, plan, replicates, per_task, test_examples_limit):
    job_dir = Path(job["dir"])
    shipped = {}
    stops = []
    phase0_code = _data_stage(job, workdir, bundle, budget, sif, hf)
    if phase0_code is not None:
        return phase0_code
    before = _standing(bundle)
    outages_before = store.outage_count(bundle)
    server_reasons = []
    upstream = {}

    def on_stop(reason):
        stops.append(reason)
        _mark_failed(workdir, reason)

    def on_retry(reason):
        stops.append(reason)
        _retry_or_fail(workdir, "judge", reason)
        if not (workdir / FAILED_MARKER).exists():
            print(JUDGE_RETRY_LINE)

    def before_stop(code):
        try:
            packed = pack_archive(bundle, workdir, job, sif, code, budget) if bundle.exists() else None
        except ArchiveError as error:
            _archive_failed(error, bundle)
            shipped["failed"] = True
            hf.flush(timeout=INTERRUPT_FLUSH_S)
            return
        shipped["packed"] = packed
        if packed is not None and packed.archive is not None:
            _ship(hf, packed)
        hf.flush(timeout=INTERRUPT_FLUSH_S)

    code = run_experiment_job(
        job_dir / job["spec"],
        job["model"],
        job_dir / job["snapshot"],
        bundle,
        replicates=replicates,
        per_task=per_task,
        budget=budget,
        library_from=job_dir / job["library_from"] if job.get("library_from") else None,
        log_dir=workdir,
        parallel=_parallel_for(job, bundle, workdir, plan, hf, replicates, per_task, upstream),
        on_serving=_serving_hook(workdir, plan, upstream, _canary_hook(job, workdir, bundle)),
        before_stop=before_stop,
        after_freeze=lambda: _ship_learning(hf, bundle, workdir),
        test_examples_limit=test_examples_limit,
        learning_stops=not _fake_backend(),
        data_dir=_data_dir(job, workdir),
        on_stop=on_stop,
        on_retry=on_retry,
        on_server=server_reasons.append,
    )
    server = _server_loss(bundle, outages_before, code, server_reasons[-1] if server_reasons else None)
    if shipped.get("failed"):
        return _archive_outcome(workdir, bundle, before, code, bool(stops), server)
    if "packed" in shipped:
        packed = shipped["packed"]
    else:
        try:
            packed = pack_archive(bundle, workdir, job, sif, code, budget) if bundle.exists() else None
        except ArchiveError as error:
            _archive_failed(error, bundle)
            return _archive_outcome(workdir, bundle, before, code, bool(stops), server)
        if packed is not None and packed.archive is not None:
            _ship(hf, packed)
    complete = packed is not None and packed.complete
    attempted = not complete and (bool(packed and packed.runs) or not budget.exhausted)
    _record_outcome(workdir, bundle, before, attempted, bool(stops), code in INTERRUPT_CODES, server)
    if packed is None or packed.archive is None:
        nothing = _nothing_packed if packed is None else _nothing_new
        return nothing(job, workdir, bundle, budget, sif, code, hf)
    if complete and not stops and code not in INTERRUPT_CODES:
        code = 0
    print("\n".join(finish_message(packed, code, budget, hf)))
    if code == 0:
        return _final_flush(workdir, bundle, hf, packed)
    hf.flush(timeout=STOP_FLUSH_S)
    return code


def _wait_for_lock(handle, budget):
    waiting = False
    with _signals() as guard:
        try:
            guard.active = True
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return None, waiting
                except OSError as error:
                    if error.errno not in LOCK_BUSY:
                        _log(f"WARNING: the work directory cannot be locked ({error}); continuing without a lock")
                        return None, waiting
                if not waiting:
                    print("Another job is working in this directory; waiting for it to finish.", flush=True)
                    waiting = True
                if not budget.can_spend(0):
                    print("The time limit was reached while waiting for the other job, so nothing was run.")
                    return 1, waiting
                time.sleep(LOCK_POLL_S)
        except Interrupted:
            print("Stopped while waiting for the other job; nothing was run.")
            return 128 + guard.signum, waiting
        finally:
            guard.active = False


def _settled_elsewhere(workdir):
    if (workdir / DONE_MARKER).exists():
        print("The other job finished every run, so there is nothing left to do.")
        return 0
    if (workdir / FAILED_MARKER).exists():
        print(f"The other job wrote {FAILED_MARKER}; fix the cause, delete it and submit again.")
        return 1
    return None


@contextlib.contextmanager
def _work_lock(workdir, budget):
    if fcntl is None:
        yield None
        return
    with (workdir / LOCK_FILE).open("a") as handle:
        try:
            code, waited = _wait_for_lock(handle, budget)
            yield _settled_elsewhere(workdir) if code is None and waited else code
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)


def _crashed(workdir, error):
    reason = f"the job crashed: {type(error).__name__}: {error}"
    traceback.print_exception(error, file=sys.stderr)
    print(f"ERROR: {reason}")
    return _retry_or_fail(workdir, "crash", reason)


def run_job(
    name,
    workdir=".",
    skip_preflight=False,
    replicates=None,
    per_task=None,
    max_hours=None,
    clock=None,
    workers=DEFAULT_WORKERS,
    test_examples_limit=None,
):
    clock = clock or time.monotonic
    started = clock()
    workdir = Path(workdir).resolve()
    try:
        job = _pick_job(name)
        hours = resolve_max_hours(max_hours)
    except (JobError, ValueError) as e:
        print(e)
        return 2
    _apply_git_sha(job)
    workdir.mkdir(parents=True, exist_ok=True)
    budget = Budget(workdir / BUNDLE_DIR, hours, clock, started)
    with _work_lock(workdir, budget) as settled:
        if settled is not None:
            return settled
        try:
            return _run_locked(
                job, workdir, budget, skip_preflight, workers, replicates, per_task, test_examples_limit
            )
        except Exception as error:
            if (workdir / FAILED_MARKER).exists():
                raise
            return _crashed(workdir, error)


def _run_locked(job, workdir, budget, skip_preflight, workers, replicates, per_task, test_examples_limit):
    bundle = workdir / BUNDLE_DIR
    apply_hf_home(job, workdir, log=_log)
    sif = _SifHash()
    blocked = _gate(job, workdir, skip_preflight, workers)
    if blocked is not None:
        if blocked not in INTERRUPT_CODES:
            _early_diagnostics(job, workdir, sif, blocked, budget)
        return blocked
    plan = plan_workers(workers)
    if plan.refuse:
        print(plan.message)
        _mark_failed(workdir, "the machine is too small for the requested workers")
        _early_diagnostics(job, workdir, sif, 1, budget)
        return 1
    if plan.workers < plan.requested:
        print(plan.message)
    hf = _hf_store(job, workdir)
    if not _hf_probe(hf, workdir):
        _stop_diagnostics(job, workdir, sif, 1, budget, hf)
        hf.close()
        return 1
    monitor = ResourceLog(workdir)
    monitor.start()
    try:
        if bundle.exists():
            store.repair_tails(bundle)
        restore(bundle, hf)
        if bundle.exists():
            store.close_stale_runs(bundle)
        return _execute(job, workdir, bundle, budget, sif, hf, plan, replicates, per_task, test_examples_limit)
    finally:
        monitor.stop()
        hf.close()


def _smoke_verdict(step=None, archive=None):
    print("SMOKE PASS" if step is None else f"SMOKE FAIL: {step}")
    if archive is not None:
        print(f"Archive: {archive.resolve()}")
    return 0 if step is None else 1


def _latest_archive(workdir):
    archives = sorted(Path(workdir).glob("popper_results_*.tar.gz"))
    return archives[-1] if archives else None


def _smoke_job(job, workdir):
    base = preflight_module.read_snapshot(job)["snapshot_id"]
    job_dir = Path(job["dir"])
    spec = json.loads((job_dir / job["spec"]).read_text(encoding="utf-8"))
    source = dict(spec["source"])
    if source.get("train_hypotheses"):
        source["train_hypotheses"] = source["train_hypotheses"][:1]
    spec = {
        **spec,
        "name": f"{spec['name']}_smoke",
        "arms": [arm for arm in spec["arms"] if arm in SMOKE_ARMS],
        "source": source,
        "popper": {**spec.get("popper", {}), "max_num_of_tests": 1},
    }
    meta = {key: value for key, value in job.items() if key != "dir"}
    meta = {
        **meta,
        "name": f"{job['name']}-smoke",
        "spec": "spec.json",
        "snapshot": str(job_dir / job["snapshot"]),
        "hf_namespace": f"smoke-{base}",
    }
    if job.get("library_from"):
        meta["library_from"] = str(job_dir / job["library_from"])
    target = Path(workdir) / SMOKE_JOB_DIR
    target.mkdir(parents=True, exist_ok=True)
    (target / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (target / "job.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return target, meta["hf_namespace"]


def _smoke_phase_runs(bundle):
    phases = store.experiment_phases(bundle)
    final = store.final_runs(bundle)
    learn = [row for row in final if store.run_phase(row, phases) == store.LEARN]
    tests = [row for row in final if store.run_phase(row, phases) == store.EVALUATE]
    return learn, tests


def _fake_backend():
    return bool(os.environ.get("POPPER_FAKE_BACKEND"))


def _smoke_runs_ok(bundle, accepted=("completed",)):
    learn, tests = _smoke_phase_runs(bundle)
    arms = sorted(row["arm"] for row in tests)
    settled = all(
        row.get("status") in accepted and row.get("error") != store.STALE_MESSAGE for row in [*learn, *tests]
    )
    return settled and len(learn) == 1 and arms == sorted(SMOKE_ARMS)


def _smoke_pushed(workdir, namespace):
    path = Path(workdir) / LEDGER
    try:
        pushed = json.loads(path.read_text(encoding="utf-8")).get("pushed", [])
    except (OSError, ValueError):
        return False
    prefixes = (f"{namespace}/parts/", f"{namespace}/archives/", f"{namespace}/{LEARN_ARCHIVE}")
    counts = [sum(1 for remote in pushed if remote.startswith(prefix)) for prefix in prefixes]
    return counts[0] >= len(SMOKE_ARMS) and counts[1] >= 1 and counts[2] >= 1


def _smoke_restore(run, workdir, bundle):
    before = set(store.merged_runs(bundle))
    shutil.rmtree(bundle)
    (workdir / DONE_MARKER).unlink(missing_ok=True)
    code = run()
    after = set(store.merged_runs(bundle))
    print(
        f"Smoke step restore: bundle deleted; restored {len(after & before)} runs from Hugging Face "
        f"and started {len(after - before)} new."
    )
    return None if code == 0 and after == before and (workdir / DONE_MARKER).is_file() else "restore"


def _smoke_steps(job, workdir, workers, skip_preflight):
    plan = plan_workers(workers)
    print(f"Smoke step resources: {plan.message}")
    if plan.refuse or plan.workers < workers:
        return "resources"
    smoke_dir, namespace = _smoke_job(job, workdir)
    bundle = workdir / BUNDLE_DIR

    def run():
        return run_job(
            smoke_dir,
            workdir,
            skip_preflight,
            replicates=1,
            per_task=1,
            workers=workers,
            test_examples_limit=SMOKE_TEST_EXAMPLES,
        )

    fake = _fake_backend()
    if run() != 0:
        uploading = not fake and find_token(workdir, log=lambda line: None)[0] is not None
        unpushed = uploading and _smoke_runs_ok(bundle) and not _smoke_pushed(workdir, namespace)
        return "hf upload" if unpushed else "run"
    if not _smoke_runs_ok(bundle, ("completed", "error") if fake else ("completed",)):
        return "merge"
    if fake or find_token(workdir, log=lambda line: None)[0] is None:
        print(FAKE_SMOKE_NOTE if fake else NO_TOKEN_SMOKE_NOTE)
        return None
    if not _smoke_pushed(workdir, namespace):
        return "hf upload"
    return _smoke_restore(run, workdir, bundle)


def run_smoke(workdir="smoke", workers=SMOKE_WORKERS, skip_preflight=False, name=None):
    try:
        job = _pick_job(name)
    except JobError as e:
        print(e)
        return _smoke_verdict("job")
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    step = _smoke_steps(job, workdir, workers, skip_preflight)
    return _smoke_verdict(step, None if step == "resources" else _latest_archive(workdir))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m cluster.job")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("job", nargs="?")
    run.add_argument("--workdir", default=".")
    run.add_argument("--skip-preflight", action="store_true")
    run.add_argument("--replicates", type=int)
    run.add_argument("--examples-per-task", type=int)
    run.add_argument("--max-hours", type=float)
    run.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    canary = commands.add_parser("canary")
    canary.add_argument("--workdir", default=".")
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--workdir", default="smoke")
    smoke.add_argument("--workers", type=int, default=SMOKE_WORKERS)
    smoke.add_argument("--skip-preflight", action="store_true")
    template = commands.add_parser("sbatch-template")
    template.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args(argv)
    if args.command == "sbatch-template":
        sys.stdout.write(render_sbatch(SBATCH_TEMPLATE.read_text(encoding="utf-8"), args.workers))
        return 0
    if args.command == "canary":
        return canary_module.run_canary(args.workdir)
    if args.command == "smoke":
        return run_smoke(workdir=args.workdir, workers=args.workers, skip_preflight=args.skip_preflight)
    return run_job(
        args.job,
        args.workdir,
        args.skip_preflight,
        args.replicates,
        args.examples_per_task,
        args.max_hours,
        workers=args.workers,
    )


if __name__ == "__main__":
    sys.exit(main())
