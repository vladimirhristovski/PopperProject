import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from cluster import canary as canary_module
from cluster import parts as parts_module
from cluster import preflight as preflight_module
from cluster import store
from cluster.budget import Budget, resolve_max_hours
from cluster.common import Interrupted, _signals, run_experiment_job
from cluster.discover import apply_hf_home, find_token
from cluster.hfstore import AUTH, LEDGER, REQUIRE_HF_ENV, HfStore
from cluster.parallel import PARTS_DIR, ArchiveError, build_parallel, learn_archive, restore, write_archive
from cluster.resourcelog import RESOURCE_LOG, ResourceLog
from cluster.resources import DEFAULT_WORKERS, plan_workers, render_sbatch
from cluster.selftest import SelfTestFailed, parallel_probe
from popper_upgrade.eval.report import report_from_bundle, write_report
from popper_upgrade.serving import logs

JOBS_DIR = Path(os.environ.get("POPPER_JOBS_DIR", Path(__file__).resolve().parent / "jobs"))
GIT_SHA_FILE = Path(__file__).resolve().parent / "GIT_SHA"
SBATCH_TEMPLATE = Path(__file__).resolve().parent / "sbatch_template.sh"
OPERATOR = "Vladimir"
MAX_LISTED_JOBS = 6
INTERRUPT_FLUSH_S = 10
FINAL_FLUSH_S = 120
LEARN_ARCHIVE = "learn.tar.gz"
DONE_MARKER = "done.marker"
FAILED_MARKER = "failed.marker"
BUNDLE_DIR = "bundle"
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
ARCHIVE_SUFFIX = ".tar.gz"
RETRY_LINE = "The GPU has too little free memory right now; the next submission will retry."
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
    archive: Path
    runs: list
    part: int
    progress: dict
    complete: bool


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


def _stage_diagnostics(workdir, stage):
    for name in ("preflight.json", RESOURCE_LOG):
        if (workdir / name).exists():
            shutil.copyfile(workdir / name, stage / name)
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
        parts_module.stage_cumulative(bundle, scratch / "view")
        write_report(report_from_bundle(scratch / "view"), stage)
        progress = budget.progress()
        complete = bool(progress) and progress["total"] > 0 and progress["done"] >= progress["total"]
        manifest = json.loads((stage / parts_module.MANIFEST).read_text(encoding="utf-8"))
        extra = {
            "part": number,
            "progress": progress,
            "complete": complete,
            "max_hours": budget.max_hours,
            "budget_reached": budget.exhausted,
            "frozen_snapshot_id": _frozen_snapshot_id(bundle) or _library_snapshot_id(job),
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
        "runs": [run["id"] for run in runs],
        "candidates": candidate_ids,
    }
    parts_module.write_parts(workdir, [*previous, record])
    return Packed(archive, runs, number, progress, complete)


def pack_diagnostics(workdir, job, sif, exit_code, budget):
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


def _gate(job, workdir, skip_preflight, workers):
    if skip_preflight:
        problem = preflight_module.prefetch_model(job)
        if problem is not None:
            print(f"The model could not be downloaded, so nothing was run: {problem}")
            _mark_failed(workdir, "the model could not be downloaded")
            return 1
        return None
    result, interrupted = _run_preflight(job, workdir, workers)
    if interrupted is not None:
        print("Stopped while checking the machine; nothing was run.")
        return interrupted
    if not result["ok"]:
        lines = preflight_message(result, workdir)
        if _retryable_refusal(result):
            print("\n".join([*lines, RETRY_LINE]))
            return 1
        print("\n".join(lines))
        _mark_failed(workdir, "the machine check failed")
        return 1
    return None


def _apply_git_sha(job):
    if GIT_SHA_FILE.is_file():
        os.environ.setdefault("POPPER_GIT_SHA", GIT_SHA_FILE.read_text(encoding="utf-8").strip())
    os.environ.setdefault("POPPER_GIT_SHA", job.get("git_sha") or "unknown")


def _hf_store(job, workdir):
    namespace = job.get("hf_namespace") or preflight_module.read_snapshot(job)["snapshot_id"]
    token, _ = find_token(workdir, log=_log)
    hf = HfStore(workdir, namespace, token=token)
    if not hf.enabled:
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


def _serving_hook(workdir, plan, upstream):
    def hook(counter, model):
        upstream.update(port=counter.upstream_port)
        if plan.workers <= 1:
            return
        try:
            parallel_probe(counter.upstream_port, model["served_model_id"])
        except SelfTestFailed:
            _mark_failed(workdir, "the parallel probe failed")
            raise

    return hook


def _ship(hf, packed):
    hf.enqueue("archives", packed.archive.name.removesuffix(ARCHIVE_SUFFIX), packed.archive)


def _ship_learning(hf, bundle, workdir):
    if hf.enabled:
        hf.enqueue("learn", "learn", learn_archive(bundle, Path(workdir) / LEARN_ARCHIVE))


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
    )


def _completed(bundle):
    return sum(1 for row in store.final_runs(bundle) if row.get("status") == "completed")


def _record_outcome(workdir, bundle, before, attempted):
    if _completed(bundle) > before:
        (Path(workdir) / FAILED_MARKER).unlink(missing_ok=True)
    elif attempted:
        _mark_failed(workdir, "the submission completed no new run")


def _archive_outcome(workdir, bundle, before, code):
    _record_outcome(workdir, bundle, before, True)
    return code if _completed(bundle) > before else code or 1


def _archive_failed(error, bundle):
    print(
        f"could not write the archive ({error.path}): {error.reason}; {error.free_gib:.1f} GiB free; "
        f"the bundle in {bundle} is intact and the next submission resumes from it"
    )


def _nothing_packed(job, workdir, bundle, budget, sif, code):
    if budget.exhausted:
        print(f"The {budget.max_hours:g}-hour limit is too short to start even one run, so nothing was run.")
        return code or 1
    try:
        archive = pack_diagnostics(workdir, job, sif, code, budget)
    except ArchiveError as error:
        _archive_failed(error, bundle)
        return code or 1
    print("\n".join(diagnostics_message(archive, workdir)))
    return code or 1


def _execute(job, workdir, bundle, budget, sif, hf, plan, replicates, per_task, test_examples_limit):
    job_dir = Path(job["dir"])
    shipped = {}
    before = _completed(bundle)
    upstream = {}

    def before_stop(code):
        try:
            packed = pack_archive(bundle, workdir, job, sif, code, budget) if bundle.exists() else None
        except ArchiveError as error:
            _archive_failed(error, bundle)
            shipped["failed"] = True
            hf.flush(timeout=INTERRUPT_FLUSH_S)
            return
        shipped["packed"] = packed
        if packed is not None:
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
        on_serving=_serving_hook(workdir, plan, upstream),
        before_stop=before_stop,
        after_freeze=lambda: _ship_learning(hf, bundle, workdir),
        test_examples_limit=test_examples_limit,
    )
    if shipped.get("failed"):
        return _archive_outcome(workdir, bundle, before, code)
    if "packed" in shipped:
        packed = shipped["packed"]
    else:
        try:
            packed = pack_archive(bundle, workdir, job, sif, code, budget) if bundle.exists() else None
        except ArchiveError as error:
            _archive_failed(error, bundle)
            return _archive_outcome(workdir, bundle, before, code)
        if packed is not None:
            _ship(hf, packed)
    _record_outcome(workdir, bundle, before, not budget.exhausted if packed is None else bool(packed.runs))
    if packed is None:
        return _nothing_packed(job, workdir, bundle, budget, sif, code)
    print("\n".join(finish_message(packed, code, budget, hf)))
    if code == 0:
        if packed.complete:
            (Path(workdir) / DONE_MARKER).write_text(store.now().isoformat(), encoding="utf-8")
        hf.enqueue_backlog(bundle / PARTS_DIR)
        hf.flush(timeout=FINAL_FLUSH_S)
    return code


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
    try:
        job = _pick_job(name)
        hours = resolve_max_hours(max_hours)
    except (JobError, ValueError) as e:
        print(e)
        return 2
    _apply_git_sha(job)
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    bundle = workdir / BUNDLE_DIR
    apply_hf_home(job, workdir, log=_log)
    blocked = _gate(job, workdir, skip_preflight, workers)
    if blocked is not None:
        return blocked
    sif = _SifHash()
    plan = plan_workers(workers)
    if plan.refuse:
        print(plan.message)
        _mark_failed(workdir, "the machine is too small for the requested workers")
        return 1
    if plan.workers < plan.requested:
        print(plan.message)
    hf = _hf_store(job, workdir)
    if not _hf_probe(hf, workdir):
        hf.close()
        return 1
    monitor = ResourceLog(workdir)
    monitor.start()
    try:
        restore(bundle, hf)
        if bundle.exists():
            store.close_stale_runs(bundle)
        budget = Budget(bundle, hours, clock, started)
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

    if run() != 0:
        return "run"
    fake = _fake_backend()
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
