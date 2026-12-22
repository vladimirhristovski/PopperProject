import hashlib
import json
import signal
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import popper_upgrade.run as run_module
from cluster import job as job_module
from cluster import resources, store
from popper_upgrade.serving import logs
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.fakes import FakeExtractor, write_job

TOTAL_RUNS = 6


def _run(env, **kwargs):
    kwargs.setdefault("skip_preflight", True)
    kwargs.setdefault("workers", 1)
    return job_module.run_job(env.job_dir, env.workdir, **kwargs)


def _latest_archive(workdir):
    return sorted(workdir.glob("popper_results_*.tar.gz"))[-1]


def _read(archive, name):
    with tarfile.open(archive) as tar:
        stem = tar.getnames()[0].split("/")[0]
        member = tar.extractfile(f"{stem}/{name}")
        return member.read().decode("utf-8")


def _read_bytes(archive, name):
    with tarfile.open(archive) as tar:
        stem = tar.getnames()[0].split("/")[0]
        return tar.extractfile(f"{stem}/{name}").read()


def _runs(archive):
    return [json.loads(line) for line in _read(archive, "runs.jsonl").splitlines()]


def _all_runs(workdir):
    rows = []
    for archive in sorted(workdir.glob("popper_results_*.tar.gz")):
        rows += _runs(archive)
    return rows


def _identity(row):
    return (row["model_name"], row["arm"], row.get("task"), row["hypothesis"], row.get("replicate"), row["permuted"])


def _sigterm_at(env, count):
    env.popper.on_validate = staticmethod(lambda n: signal.raise_signal(signal.SIGTERM) if n == count else None)


def test_archive_carries_the_log_tails(job_env):
    job_env.workdir.mkdir(parents=True)
    (job_env.workdir / "vllm.log").write_bytes(b"x" * logs.TAIL_BYTES + b"tail-of-vllm")
    (job_env.workdir / "proxy.log").write_text("proxy line\n", encoding="utf-8")

    _run(job_env)

    archive = _latest_archive(job_env.workdir)
    vllm_log = _read_bytes(archive, "vllm.log")
    assert len(vllm_log) == logs.TAIL_BYTES
    assert vllm_log.endswith(b"tail-of-vllm")
    assert _read(archive, "proxy.log").endswith("proxy line\n")
    assert job_env.server.log_paths[-1] == job_env.workdir / "vllm.log"


def test_archive_without_server_logs_has_none(job_env):
    _run(job_env)

    with tarfile.open(_latest_archive(job_env.workdir)) as tar:
        assert not [name for name in tar.getnames() if name.endswith(".log")]


def test_resume_skips_completed_runs(job_env):
    _sigterm_at(job_env, 3)

    first = _run(job_env)

    assert first == 128 + signal.SIGTERM
    assert len(job_env.popper.validations) == 3
    job_env.popper.on_validate = None
    job_env.popper.validations.clear()

    second = _run(job_env)

    assert second == 0
    assert len(job_env.popper.validations) == TOTAL_RUNS - 2
    rows = _runs(_latest_archive(job_env.workdir))
    assert len(rows) == TOTAL_RUNS - 2
    assert {row["status"] for row in rows} == {"completed"}
    final = [row for row in _all_runs(job_env.workdir) if row["status"] == "completed"]
    assert len(final) == TOTAL_RUNS
    assert set(Counter(_identity(row) for row in final).values()) == {1}


def test_sigterm_still_packs_archive(job_env, capsys):
    _sigterm_at(job_env, 2)

    code = _run(job_env)

    assert code == 128 + signal.SIGTERM
    archive = _latest_archive(job_env.workdir)
    rows = _runs(archive)
    assert Counter(row["status"] for row in rows) == {"completed": 1, "error": 1}
    assert "received signal" in next(row for row in rows if row["status"] == "error")["error"]
    manifest = json.loads(_read(archive, "manifest.json"))
    assert manifest["exit_code"] == code
    lines = capsys.readouterr().out.strip().splitlines()
    assert "run the same command again" in "\n".join(lines)
    assert lines[-1].endswith(archive.name)


def test_sigterm_is_not_swallowed_by_agent_code(job_env, monkeypatch):
    original = job_env.popper.validate

    def swallowing(self, hypothesis):
        try:
            return original(self, hypothesis)
        except Exception:
            return {"parsed_result": {"conclusion": True}, "last_message": "recovered"}

    monkeypatch.setattr(job_env.popper, "validate", swallowing)
    _sigterm_at(job_env, 2)

    code = _run(job_env)

    assert code == 128 + signal.SIGTERM
    assert len(job_env.popper.validations) == 2
    rows = _runs(_latest_archive(job_env.workdir))
    assert Counter(row["status"] for row in rows) == {"completed": 1, "error": 1}


def test_sigterm_while_checking_machine_runs_nothing(job_env, monkeypatch, capsys):
    def interrupted(job, workdir, workers=None):
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(job_module.preflight_module, "run_preflight", interrupted)

    code = _run(job_env, skip_preflight=False)

    assert code == 128 + signal.SIGTERM
    assert job_env.popper.validations == []
    assert list(job_env.workdir.glob("popper_results_*")) == []
    assert "nothing was run" in capsys.readouterr().out


def test_manifest_fields(job_env, tmp_path, monkeypatch):
    sif = tmp_path / "popper_upgrade.sif"
    sif.write_bytes(b"sif bytes")
    monkeypatch.setenv("APPTAINER_CONTAINER", str(sif))
    monkeypatch.setattr(job_module, "_gpu", lambda: {"name": "Test GPU", "vram_gb": 80.0})
    monkeypatch.setattr(job_module, "_popper_commit", lambda: "popper-sha")

    assert _run(job_env) == 0

    manifest = json.loads(_read(_latest_archive(job_env.workdir), "manifest.json"))
    assert manifest["job"] == "demo"
    assert manifest["model"] == job_env.job["model"]
    assert manifest["snapshot_id"] == "snap-1"
    assert manifest["git_sha"] == "job-build-sha"
    assert manifest["sif_sha256"] == hashlib.sha256(b"sif bytes").hexdigest()
    assert manifest["sif_path"] == str(sif)
    assert manifest["popper_sha"] == "popper-sha"
    assert manifest["gpu"] == {"name": "Test GPU", "vram_gb": 80.0}
    assert manifest["exit_code"] == 0
    assert (manifest["n_runs"], manifest["n_completed"], manifest["n_errors"]) == (TOTAL_RUNS, TOTAL_RUNS, 0)
    extra = {"created_at", "host", "finished_at", "vllm_version", "model_revision", "runs_without_tokens"}
    assert extra <= set(manifest)


def test_manifest_records_the_pinned_revision_and_falls_back_to_the_main_ref(tmp_path, monkeypatch):
    sha = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    sif = type("Sif", (), {"path": None, "result": lambda self: None})()
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(job_module, "_gpu", lambda: None)
    monkeypatch.setattr(job_module, "_vllm_version", lambda: None)
    monkeypatch.setattr(job_module, "_popper_commit", lambda: None)
    pinned = write_job(tmp_path / "pinned", revision=sha)
    plain = write_job(tmp_path / "plain")
    served = job_module.preflight_module.model_row(plain)["served_model_id"].replace("/", "--")
    refs = tmp_path / "hf" / "hub" / f"models--{served}" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("mainsha")

    assert job_module.build_manifest({}, pinned, [], sif, 0)["model_revision"] == sha
    assert job_module.build_manifest({}, plain, [], sif, 0)["model_revision"] == "mainsha"


def test_vllm_version_is_read_from_the_serving_interpreter(monkeypatch):
    monkeypatch.setenv("POPPER_VLLM_PYTHON", sys.executable)
    monkeypatch.setattr(
        job_module.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="9.9.9"),
    )

    assert job_module._vllm_version() == "9.9.9"


def test_vllm_version_is_none_when_the_serving_interpreter_is_missing(monkeypatch):
    monkeypatch.setenv("POPPER_VLLM_PYTHON", "/nonexistent/python")

    assert job_module._vllm_version() is None


def test_archive_layout_and_summary(job_env):
    assert _run(job_env) == 0

    archive = _latest_archive(job_env.workdir)
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    stem = archive.name.removesuffix(".tar.gz")
    expected = {stem, *(f"{stem}/{name}" for name in ("manifest.json", "runs.jsonl", "summary.md", "summary.csv"))}
    assert expected <= set(names)
    assert f"{stem}/experiments.jsonl" in names
    assert "demo_spec" in _read(archive, "summary.md")
    assert not [path for path in job_env.workdir.iterdir() if path.name.startswith(".stage_")]


def test_preflight_json_is_packed_when_checks_pass(job_env, monkeypatch):
    def passing(job, workdir, workers=None):
        result = {"ok": True, "checks": [{"name": "gpu", "ok": True, "detail": "fine"}]}
        (workdir / "preflight.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    monkeypatch.setattr(job_module.preflight_module, "run_preflight", passing)

    assert _run(job_env, skip_preflight=False) == 0

    assert json.loads(_read(_latest_archive(job_env.workdir), "preflight.json"))["ok"] is True


def test_failed_preflight_writes_no_archive_and_names_the_file(job_env, monkeypatch, capsys):
    def failing(job, workdir, workers=None):
        result = {"ok": False, "checks": [{"name": "gpu", "ok": False, "detail": "no NVIDIA GPU is visible"}]}
        (workdir / "preflight.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    monkeypatch.setattr(job_module.preflight_module, "run_preflight", failing)

    code = _run(job_env, skip_preflight=False)

    assert code == 1
    assert list(job_env.workdir.glob("popper_results_*")) == []
    assert job_env.popper.validations == []
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) <= 10
    assert "no NVIDIA GPU is visible" in lines[1]
    assert lines[-1].endswith("preflight.json")


def test_finish_message_names_the_archive_and_has_no_upload_line(job_env, monkeypatch, capsys):
    _fake_store(monkeypatch, [])
    assert _run(job_env) == 0

    archive = _latest_archive(job_env.workdir)
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == f"ALL DONE — send this file to Vladimir: {archive.resolve()}"
    assert not any("upload" in line.lower() for line in lines)
    assert len(lines) <= 10


def test_stale_running_rows_are_closed_before_resuming(job_env):
    bundle = job_env.workdir / "bundle"
    bundle.mkdir(parents=True)
    (bundle / "runs.jsonl").write_text(json.dumps({"id": "r1", "status": "running"}) + "\n", encoding="utf-8")

    assert store.close_stale_runs(bundle) == 1

    merged = store.merged_runs(bundle)
    assert merged["r1"]["status"] == "error"
    assert store.close_stale_runs(bundle) == 0


def test_default_job_is_the_only_one_installed(job_env, monkeypatch):
    monkeypatch.setattr(job_module, "JOBS_DIR", job_env.tmp_path / "jobs")

    assert job_module.list_jobs() == ["demo"]
    assert job_module.run_job(None, job_env.workdir, skip_preflight=True, workers=1) == 0


def test_several_jobs_are_listed(job_env, monkeypatch, capsys):
    write_job(job_env.tmp_path / "jobs" / "other", name="other")
    monkeypatch.setattr(job_module, "JOBS_DIR", job_env.tmp_path / "jobs")

    assert job_module.run_job(None, job_env.workdir, skip_preflight=True, workers=1) == 2

    out = capsys.readouterr().out
    assert "demo" in out
    assert "other" in out
    assert job_env.popper.validations == []


def test_no_jobs_is_reported(job_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "JOBS_DIR", job_env.tmp_path / "nowhere")

    assert job_module.run_job(None, job_env.workdir, skip_preflight=True, workers=1) == 2
    assert "no job" in capsys.readouterr().out


def test_unknown_job_name_is_refused(job_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "JOBS_DIR", job_env.tmp_path / "jobs")

    assert job_module.run_job("missing", job_env.workdir, skip_preflight=True, workers=1) == 2
    assert "no job called missing" in capsys.readouterr().out


def test_nothing_recorded_means_no_archive(job_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1
    assert list(job_env.workdir.glob("popper_results_*")) == []
    assert "no results" in capsys.readouterr().out


def test_replicates_override_reaches_the_experiment(job_env):
    assert _run(job_env, replicates=1) == 0

    assert len(job_env.popper.validations) == 4


def test_main_parses_the_runscript_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(job_module, "run_job", lambda *args, **kwargs: calls.append((*args, kwargs["workers"])) or 0)

    assert job_module.main(["run", "demo", "--skip-preflight", "--replicates", "1"]) == 0
    assert job_module.main(["run"]) == 0
    assert job_module.main(["run", "--max-hours", "2.5"]) == 0
    assert calls == [
        ("demo", ".", True, 1, None, None, 8),
        (None, ".", False, None, None, None, 8),
        (None, ".", False, None, None, 2.5, 8),
    ]


TRAIN = ["train one", "train two"]


def _lines(archive, name):
    return [json.loads(line) for line in _read(archive, name).splitlines()]


def _learning_job(env, monkeypatch, skills):
    monkeypatch.setattr(run_module, "SkillExtractor", lambda llm, **kwargs: FakeExtractor(skills))
    return write_job(env.tmp_path / "jobs" / "learn", name="learn", arms=("baseline", "skills"), train=TRAIN)


def test_two_phase_job_learns_freezes_and_evaluates(job_env, monkeypatch):
    skill = Skill("x", "compare groups", "template", "", "social science", "train one")
    job = _learning_job(job_env, monkeypatch, [skill])

    assert job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1) == 0

    archive = _latest_archive(job_env.workdir)
    experiments = {row["spec"]["phase"]: row for row in _lines(archive, "experiments.jsonl")}
    assert set(experiments) == {"learn", "evaluate"}
    freeze = json.loads(_read(archive, "freeze.json"))
    assert (freeze["candidates"], freeze["learned_skills"], freeze["approved_skills"]) == (1, 1, 1)
    assert freeze["empty_library"] is False
    runs = _runs(archive)
    learn_runs = [row for row in runs if row["experiment_id"] == experiments["learn"]["id"]]
    test_runs = [row for row in runs if row["experiment_id"] == experiments["evaluate"]["id"]]
    assert {row["arm"] for row in learn_runs} == {"skills_reviewer"}
    assert len(learn_runs) == len(TRAIN)
    assert {row["library_snapshot_id"] for row in learn_runs} == {freeze["base_snapshot_id"]}
    assert {row["library_snapshot_id"] for row in test_runs} == {freeze["snapshot_id"]}
    assert not {row["hypothesis"] for row in test_runs} & set(TRAIN)
    summary = _read(archive, "summary.md")
    assert "Learning phase" in summary
    assert "empty_library" not in summary
    manifest = json.loads(_read(archive, "manifest.json"))
    assert manifest["snapshot_id"] == freeze["base_snapshot_id"]


def test_a_library_that_gained_no_skills_stops_the_job_before_evaluation(job_env, monkeypatch, capsys):
    job = _learning_job(job_env, monkeypatch, [])
    monkeypatch.setattr(job_module, "_fake_backend", lambda: False)

    code = job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1)

    assert code != 0
    assert "the skill arms would equal the baseline" in capsys.readouterr().out
    archive = _latest_archive(job_env.workdir)
    phases = {row["spec"]["phase"] for row in _lines(archive, "experiments.jsonl")}
    assert phases == {"learn"}


def test_empty_learned_library_is_flagged_and_evaluation_still_runs_on_the_fake_backend(job_env, monkeypatch):
    job = _learning_job(job_env, monkeypatch, [])
    monkeypatch.setattr(job_module, "_fake_backend", lambda: True)

    assert job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1) == 0

    archive = _latest_archive(job_env.workdir)
    assert json.loads(_read(archive, "freeze.json"))["empty_library"] is True
    assert "empty_library" in _read(archive, "summary.md")
    evaluate = next(row for row in _lines(archive, "experiments.jsonl") if row["spec"]["phase"] == "evaluate")
    completed = [row for row in _runs(archive) if row["experiment_id"] == evaluate["id"]]
    assert completed
    assert {row["status"] for row in completed} == {"completed"}


def test_two_phase_job_resumes_without_relearning(job_env, monkeypatch):
    skill = Skill("x", "compare groups", "template", "", "social science", "train one")
    job = _learning_job(job_env, monkeypatch, [skill])
    _sigterm_at(job_env, len(TRAIN) + 2)

    first = job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1)

    assert first == 128 + signal.SIGTERM
    job_env.popper.on_validate = None
    assert job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1) == 0
    trained = [hypothesis for hypothesis in job_env.popper.validations if hypothesis in TRAIN]
    assert sorted(trained) == sorted(TRAIN)
    archive = _latest_archive(job_env.workdir)
    freeze = json.loads(_read(archive, "freeze.json"))
    evaluated = [row for row in _runs(archive) if row.get("library_snapshot_id") == freeze["snapshot_id"]]
    assert len(evaluated) == len({_identity(row) for row in evaluated})


def test_library_from_skips_learning_and_evaluates_with_the_supplied_library(job_env, monkeypatch):
    from popper_upgrade.tests.fakes import FakeEmbedder, write_snapshot

    skill = Skill("x", "compare groups", "template", "", "social science", "train one")
    job = _learning_job(job_env, monkeypatch, [skill])
    job_dir = job_env.tmp_path / "jobs" / "learn"
    write_snapshot(job_dir / "library.json", [], FakeEmbedder(), snapshot_id="shared-library")
    meta = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    (job_dir / "job.json").write_text(json.dumps({**meta, "library_from": "library.json"}), encoding="utf-8")

    assert job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1) == 0

    archive = _latest_archive(job_env.workdir)
    experiments = _lines(archive, "experiments.jsonl")
    assert [row["spec"].get("phase") for row in experiments] == [None]
    runs = _runs(archive)
    assert {row["library_snapshot_id"] for row in runs} == {"shared-library"}
    assert not {row["hypothesis"] for row in runs} & set(TRAIN)
    assert "freeze.json" not in tarfile.open(archive).getnames()
    assert json.loads(_read(archive, "manifest.json"))["frozen_snapshot_id"] == "shared-library"


def test_serving_failure_packs_a_diagnostics_archive_and_names_the_logs(job_env, monkeypatch, capsys):
    _fake_store(monkeypatch, [])
    job_env.workdir.mkdir(parents=True)
    (job_env.workdir / "vllm.log").write_text("INFO starting\nRuntimeError: triton failed to compile\n")
    (job_env.workdir / "proxy.log").write_text("[proxy] POST failed\n")
    (job_env.workdir / "preflight.json").write_text('{"ok": true}')
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1

    archives = list(job_env.workdir.glob("popper_diagnostics_demo_*.tar.gz"))
    assert len(archives) == 1
    assert list(job_env.workdir.glob("popper_results_*")) == []
    out = capsys.readouterr().out.splitlines()
    assert "no results" in out[0]
    assert str(job_env.workdir.resolve() / "vllm.log") in out[1]
    assert str(job_env.workdir.resolve() / "proxy.log") in out[1]
    assert out[-1].startswith("Please send this file to Vladimir:")
    assert archives[0].name in out[-1]
    with tarfile.open(archives[0]) as tar:
        names = {name.split("/", 1)[1] for name in tar.getnames() if "/" in name}
    assert names == {"manifest.json", "vllm.log", "proxy.log", "preflight.json", "resources.jsonl"}
    manifest = json.loads(_read(archives[0], "manifest.json"))
    assert manifest["diagnostics_only"] is True
    assert manifest["n_runs"] == 0
    assert "triton failed" in manifest["last_vllm_log_error"]


def test_diagnostics_archive_is_made_without_any_logs(job_env, monkeypatch, capsys):
    _fake_store(monkeypatch, [])
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1

    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2
    assert len(list(job_env.workdir.glob("popper_diagnostics_demo_*.tar.gz"))) == 1


def test_skipped_preflight_still_downloads_the_model_first(job_env, monkeypatch, capsys):
    def refuse(job, say=print):
        return "cannot reach Hugging Face"

    monkeypatch.setattr(job_module.preflight_module, "prefetch_model", refuse)

    assert _run(job_env) == 1

    assert "cannot reach Hugging Face" in capsys.readouterr().out
    assert job_env.popper.validations == []
    assert list(job_env.workdir.glob("popper_*.tar.gz")) == []


class _Store:
    def __init__(self, order, workdir, namespace, token=None, probe=(True, "ok", None), **kwargs):
        self.order = order
        self.probe = probe
        self.namespace = namespace
        self.token = token
        self.enabled = True

    def reachable(self):
        return False

    def probe_write(self, timeout=None):
        self.order.append("probe")
        return self.probe

    def enqueue(self, kind, name, path):
        self.order.append(f"enqueue:{kind}")

    def enqueue_backlog(self, directory):
        self.order.append("backlog")

    def flush(self, timeout=None):
        self.order.append(f"flush:{timeout}")
        return True

    def close(self):
        pass


def _fake_store(monkeypatch, order, probe=(True, "ok", None)):
    monkeypatch.setenv("HF_UPLOAD_TOKEN", "secret-token-value")
    monkeypatch.setattr(
        job_module,
        "HfStore",
        lambda workdir, namespace, token=None, **kw: _Store(order, workdir, namespace, token, probe=probe),
    )


def _plan(requested, workers):
    return resources.WorkerPlan(requested, workers, workers, 16, 64 * resources.GIB, False, "capped to three")


def test_interrupt_packs_before_server_stop(job_env, monkeypatch):
    order = []
    original = job_module.pack_archive
    monkeypatch.setattr(
        job_module, "pack_archive", lambda *args, **kwargs: order.append("pack") or original(*args, **kwargs)
    )
    monkeypatch.setattr(job_env.server, "stop", lambda self: order.append("stop"))
    _fake_store(monkeypatch, order)
    _sigterm_at(job_env, 2)

    code = _run(job_env)

    assert code == 128 + signal.SIGTERM
    assert order.index("pack") < order.index("stop")
    assert order.count("pack") == 1
    assert order[order.index("pack") :][:3] == ["pack", "enqueue:archives", "flush:10"]
    assert order.index("flush:10") < order.index("stop")
    manifest = json.loads(_read(_latest_archive(job_env.workdir), "manifest.json"))
    assert manifest["exit_code"] == code


def test_workers_one_is_the_unchanged_serial_path(job_env, monkeypatch):
    seen = {}
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: seen.update(kwargs) or 1)
    monkeypatch.setattr(job_module, "build_parallel", lambda *args, **kwargs: pytest.fail("built"))

    _run(job_env, workers=1)

    assert seen["parallel"] is None


@pytest.mark.parametrize("fake", [True, False])
def test_the_learning_stops_are_off_only_for_the_fake_backend(job_env, monkeypatch, fake):
    seen = {}
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: seen.update(kwargs) or 1)
    monkeypatch.setattr(job_module, "_fake_backend", lambda: fake)

    _run(job_env, workers=1)

    assert seen["learning_stops"] is (not fake)


def test_more_workers_build_the_parallel_callable_from_the_plan(job_env, monkeypatch, capsys):
    seen, built = {}, {}
    marker = object()
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: seen.update(kwargs) or 1)
    monkeypatch.setattr(
        job_module, "build_parallel", lambda *args, **kwargs: built.update(args=args, kwargs=kwargs) or marker
    )
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: _plan(requested, 3))
    probes = []
    monkeypatch.setattr(job_module, "parallel_probe", lambda *args: probes.append(args))

    _run(job_env, workers=8, replicates=2, per_task=1)

    snapshot = json.loads((Path(job_env.job_dir) / "snapshot.json").read_text(encoding="utf-8"))
    args = built["args"]
    assert seen["parallel"] is marker
    assert args[3] == 3
    assert args[4].namespace == snapshot["snapshot_id"]
    assert Path(args[5]) == job_env.workdir.resolve() / "bundle" / "frozen_snapshot.json"
    assert args[6]["name"] == snapshot["models"][0]["name"]
    assert args[7]() == snapshot["models"][0]["port"] + 1
    seen["on_serving"](SimpleNamespace(upstream_port=9123), args[6])
    assert args[7]() == 9123
    assert probes == [(9123, args[6]["served_model_id"])]
    assert (built["kwargs"]["replicates"], built["kwargs"]["per_task"]) == (2, 1)
    assert "capped to three" in capsys.readouterr().out


def test_library_from_is_the_worker_library(job_env, monkeypatch):
    built = {}
    meta_path = Path(job_env.job_dir) / "job.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**meta, "library_from": "library.json"}), encoding="utf-8")
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)
    monkeypatch.setattr(job_module, "build_parallel", lambda *args, **kwargs: built.update(args=args))
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: _plan(requested, 2))

    _run(job_env, workers=2)

    assert Path(built["args"][5]) == Path(job_env.job_dir).resolve() / "library.json"


def test_no_token_warns_loudly_in_finish_message(job_env, capsys, monkeypatch):
    monkeypatch.delenv("HF_UPLOAD_TOKEN", raising=False)

    assert _run(job_env) == 0

    out = capsys.readouterr().out
    assert out.count(job_module.NO_TOKEN_WARNING) == 2
    assert out.strip().splitlines()[-1].endswith(_latest_archive(job_env.workdir).name)
    assert out.index(job_module.NO_TOKEN_WARNING) < out.index("Part 1")


def test_a_token_means_no_warning(job_env, capsys, monkeypatch):
    order = []
    _fake_store(monkeypatch, order)

    assert _run(job_env) == 0

    out = capsys.readouterr().out
    assert job_module.NO_TOKEN_WARNING not in out
    assert "secret-token-value" not in out
    assert order.count("enqueue:archives") == 1


def test_resources_jsonl_is_packed_in_archive_and_diagnostics(job_env, monkeypatch):
    assert _run(job_env) == 0

    lines = _read(_latest_archive(job_env.workdir), "resources.jsonl").splitlines()
    assert lines and all("ts" in json.loads(line) for line in lines)

    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)
    other = job_env.workdir.parent / "work2"

    assert job_module.run_job(job_env.job_dir, other, skip_preflight=True, workers=1) == 1

    diagnostics = sorted(other.glob("popper_diagnostics_*.tar.gz"))[-1]
    assert _read(diagnostics, "resources.jsonl").strip()


def test_cli_accepts_workers(monkeypatch):
    calls = []
    monkeypatch.setattr(job_module, "run_job", lambda *args, **kwargs: calls.append(kwargs) or 0)

    assert job_module.main(["run", "--workers", "3"]) == 0

    assert calls == [{"workers": 3}]


def _resources_only(job, workdir, workers=resources.DEFAULT_WORKERS):
    check = job_module.preflight_module.check_resources(job, workers)
    result = {"ok": check["ok"], "checks": [check]}
    (workdir / "preflight.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def _nine_cpu_allocation(monkeypatch):
    monkeypatch.setattr(job_module.preflight_module, "run_preflight", _resources_only)
    monkeypatch.setattr(job_module.preflight_module.resources, "effective_cpus", lambda: 9)
    monkeypatch.setattr(job_module.preflight_module.resources, "memory_limit_bytes", lambda: 64 * resources.GIB)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)


def test_preflight_resource_check_uses_the_requested_worker_count(job_env, monkeypatch):
    _nine_cpu_allocation(monkeypatch)

    _run(job_env, skip_preflight=False, workers=2)

    check = json.loads((job_env.workdir / "preflight.json").read_text(encoding="utf-8"))["checks"][0]
    assert check["ok"] is True
    assert check["detail"].startswith("2 workers fit")


def test_preflight_reports_the_cap_without_refusing_when_more_workers_are_requested(job_env, monkeypatch):
    _nine_cpu_allocation(monkeypatch)

    _run(job_env, skip_preflight=False, workers=8)

    check = json.loads((job_env.workdir / "preflight.json").read_text(encoding="utf-8"))["checks"][0]
    assert check["ok"] is True
    assert "8 workers were requested" in check["detail"] and "running 2" in check["detail"]


def test_run_job_passes_its_workers_to_preflight(job_env, monkeypatch):
    seen = []

    def spy(job, workdir, workers=None):
        seen.append(workers)
        return {"ok": False, "checks": [{"name": "gpu", "ok": False, "detail": "stop here"}]}

    monkeypatch.setattr(job_module.preflight_module, "run_preflight", spy)

    _run(job_env, skip_preflight=False, workers=3)

    assert seen == [3]


def _failing_validations(env):
    def fail(count):
        raise RuntimeError("the fake backend gave no analysis")

    env.popper.on_validate = staticmethod(fail)


def test_backlog_is_enqueued_before_the_final_flush(job_env, monkeypatch):
    order = []
    _fake_store(monkeypatch, order)

    assert _run(job_env) == 0

    final = len(order) - 1 - order[::-1].index("backlog")
    assert order.count("backlog") == 2
    assert order.index("enqueue:archives") < final < order.index(f"flush:{job_module.FINAL_FLUSH_S}")


def test_interrupt_flush_budget_fits_the_grace_window():
    assert job_module.INTERRUPT_FLUSH_S == 10


def test_failed_preflight_writes_the_failed_marker(job_env, monkeypatch):
    def failing(job, workdir, workers=None):
        return {"ok": False, "checks": [{"name": "gpu", "ok": False, "detail": "no NVIDIA GPU is visible"}]}

    monkeypatch.setattr(job_module.preflight_module, "run_preflight", failing)

    assert _run(job_env, skip_preflight=False) == 1

    assert (job_env.workdir / job_module.FAILED_MARKER).read_text(encoding="utf-8").strip()


def test_resource_refusal_writes_the_failed_marker_and_runs_nothing(job_env, monkeypatch, capsys):
    refusal = resources.WorkerPlan(8, 1, 0, 2, 8 * resources.GIB, True, "too small for 8 workers")
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: refusal)

    assert _run(job_env, workers=8) == 1

    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()
    assert "too small for 8 workers" in capsys.readouterr().out
    assert job_env.popper.validations == []


def test_prefetch_failure_writes_the_failed_marker(job_env, monkeypatch):
    monkeypatch.setattr(job_module.preflight_module, "prefetch_model", lambda job, say=print: "no network")

    assert _run(job_env) == 1

    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()


def test_interrupted_preflight_writes_no_failed_marker(job_env, monkeypatch):
    interrupted = lambda job, workdir, workers=None: signal.raise_signal(signal.SIGTERM)  # noqa: E731
    monkeypatch.setattr(job_module.preflight_module, "run_preflight", interrupted)

    assert _run(job_env, skip_preflight=False) == 128 + signal.SIGTERM

    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()


def test_submission_whose_runs_only_fail_uses_attempts_and_writes_no_failed_marker(job_env):
    _failing_validations(job_env)

    assert _run(job_env) == 0

    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()
    assert not (job_env.workdir / job_module.DONE_MARKER).exists()
    assert len(store.final_runs(job_env.workdir / "bundle")) == TOTAL_RUNS
    assert store.attempt_count(job_env.workdir / "bundle") == TOTAL_RUNS


def test_submission_without_a_new_completed_run_or_attempt_writes_the_failed_marker_and_progress_removes_it(
    job_env, monkeypatch
):
    original = job_module.run_experiment_job
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1
    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()
    assert not (job_env.workdir / job_module.DONE_MARKER).exists()

    monkeypatch.setattr(job_module, "run_experiment_job", original)
    assert _run(job_env) == 0
    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()
    assert (job_env.workdir / job_module.DONE_MARKER).is_file()


def test_partial_progress_removes_a_stale_failed_marker(job_env):
    job_env.workdir.mkdir(parents=True)
    (job_env.workdir / job_module.FAILED_MARKER).write_text("old", encoding="utf-8")
    _sigterm_at(job_env, 3)

    assert _run(job_env) == 128 + signal.SIGTERM

    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()


def test_a_run_with_no_recorded_runs_writes_the_failed_marker(job_env, monkeypatch):
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1

    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()


def test_archives_are_written_under_a_temporary_name_and_renamed(job_env, monkeypatch):
    seen = []
    original = job_module.os.replace

    def spy(source, target):
        seen.append((Path(source), Path(target)))
        original(source, target)

    monkeypatch.setattr(job_module.os, "replace", spy)

    assert _run(job_env) == 0

    archives = [(source, target) for source, target in seen if target.name.startswith("popper_results_")]
    assert len(archives) == 1
    source, target = archives[0]
    assert source != target and source.parent == target.parent and target.is_file() and not source.exists()
    assert not [path for path in job_env.workdir.iterdir() if path.name.endswith(".tmp")]

    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)
    seen.clear()
    other = job_env.workdir.parent / "work2"

    assert job_module.run_job(job_env.job_dir, other, skip_preflight=True, workers=1) == 1

    diagnostics = [(source, target) for source, target in seen if target.name.startswith("popper_diagnostics_")]
    assert len(diagnostics) == 1 and diagnostics[0][0] != diagnostics[0][1] and diagnostics[0][1].is_file()


def _worker_logs(workdir):
    parts = workdir / "bundle" / "parts"
    parts.mkdir(parents=True)
    (parts / "bad.log").write_bytes(b"A" * 50_000 + b"bad-tail")
    (parts / "ok.log").write_bytes(b"fine")
    (parts / "ok.tar.gz").write_bytes(b"x")


def test_failed_worker_log_tails_are_packed_in_the_results_archive(job_env):
    _worker_logs(job_env.workdir)

    assert _run(job_env) == 0

    archive = _latest_archive(job_env.workdir)
    tail = _read_bytes(archive, "logs/workers/bad.log")
    assert len(tail) == job_module.WORKER_LOG_TAIL_BYTES == 20 * 1024 and tail.endswith(b"bad-tail")
    with tarfile.open(archive) as tar:
        assert not [name for name in tar.getnames() if name.endswith("logs/workers/ok.log")]


def test_failed_worker_log_tails_are_packed_in_the_diagnostics_archive(job_env, monkeypatch):
    _worker_logs(job_env.workdir)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1

    diagnostics = sorted(job_env.workdir.glob("popper_diagnostics_*.tar.gz"))[-1]
    assert _read_bytes(diagnostics, "logs/workers/bad.log").endswith(b"bad-tail")


def test_examples_limit_for_tests_defaults_to_none_and_reaches_the_experiment(job_env, monkeypatch):
    seen = []
    original = job_module.run_experiment_job
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **kw: seen.append(kw) or original(*a, **kw))

    assert _run(job_env, per_task=1) == 0
    assert seen[-1]["test_examples_limit"] is None
    other = job_env.workdir.parent / "work2"
    assert job_module.run_job(job_env.job_dir, other, skip_preflight=True, workers=1, test_examples_limit=1) == 0
    assert seen[-1]["test_examples_limit"] == 1


def _probe_env(monkeypatch, workers):
    seen, probes = {}, []
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: seen.update(kwargs) or 1)
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: _plan(requested, workers))
    monkeypatch.setattr(job_module, "parallel_probe", lambda *args: probes.append(args))
    return seen, probes


def test_workers_one_skips_the_parallel_probe(job_env, monkeypatch):
    seen, probes = _probe_env(monkeypatch, 1)

    _run(job_env, workers=1)
    seen["on_serving"](SimpleNamespace(upstream_port=9123), {"served_model_id": "m"})

    assert probes == []


def test_failing_parallel_probe_aborts_before_learn(job_env, monkeypatch, capsys):
    packed = []
    original = job_module.pack_archive
    monkeypatch.setattr(
        job_module, "pack_archive", lambda *args, **kwargs: packed.append(args[4]) or original(*args, **kwargs)
    )
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: _plan(requested, 2))

    def failing(port, model_id):
        raise job_module.SelfTestFailed(f"parallel probe failed on port {port}: request 1 timed out")

    monkeypatch.setattr(job_module, "parallel_probe", failing)

    code = _run(job_env, workers=2)

    out = capsys.readouterr().out
    assert code == 1
    assert "parallel probe failed" in out and "request 1 timed out" in out
    assert job_env.popper.validations == []
    assert store.final_runs(job_env.workdir / "bundle") == []
    assert packed == [1]
    assert list(job_env.workdir.glob("popper_*.tar.gz"))
    assert (job_env.workdir / "failed.marker").is_file()


def test_failed_hf_probe_aborts_only_when_required(job_env, monkeypatch, capsys):
    started = []
    _fake_store(monkeypatch, [], probe=(False, "connection refused", "network"))
    monkeypatch.setattr(job_env.server, "start", lambda self: started.append(1) or True)
    monkeypatch.setenv("POPPER_REQUIRE_HF", "1")

    code = _run(job_env)

    captured = capsys.readouterr()
    assert code == 1
    assert started == []
    assert job_env.popper.validations == []
    assert (job_env.workdir / "failed.marker").is_file()
    assert "HF write probe failed: connection refused" in captured.out + captured.err

    (job_env.workdir / "failed.marker").unlink()
    monkeypatch.delenv("POPPER_REQUIRE_HF")

    code = _run(job_env)

    captured = capsys.readouterr()
    assert code == 0
    assert started == [1]
    assert "HF write probe failed: connection refused" in captured.out + captured.err


@pytest.mark.parametrize("status", [401, 403])
def test_authentication_failure_of_the_hf_probe_aborts_before_vllm_without_require(
    job_env, monkeypatch, capsys, status
):
    started = []
    _fake_store(monkeypatch, [], probe=(False, f"HfHubHTTPError: {status} denied", "auth"))
    monkeypatch.setattr(job_env.server, "start", lambda self: started.append(1) or True)
    monkeypatch.delenv("POPPER_REQUIRE_HF", raising=False)

    code = _run(job_env)

    captured = capsys.readouterr()
    assert code == 1
    assert started == []
    assert job_env.popper.validations == []
    assert (job_env.workdir / "failed.marker").is_file()
    assert f"{status} denied" in captured.out + captured.err
    assert "secret-token-value" not in captured.out + captured.err


@pytest.mark.parametrize("kind", ["timeout", "network", "other"])
def test_non_authentication_hf_probe_failures_only_warn_without_require(job_env, monkeypatch, capsys, kind):
    started = []
    _fake_store(monkeypatch, [], probe=(False, "no answer within 60 s", kind))
    monkeypatch.setattr(job_env.server, "start", lambda self: started.append(1) or True)
    monkeypatch.delenv("POPPER_REQUIRE_HF", raising=False)

    code = _run(job_env)

    captured = capsys.readouterr()
    assert code == 0
    assert started == [1]
    assert not (job_env.workdir / "failed.marker").exists()
    assert "HF write probe failed: no answer within 60 s" in captured.out + captured.err


def test_authentication_failure_with_a_real_store_aborts_on_a_403(job_env, monkeypatch):
    import requests
    from huggingface_hub.errors import HfHubHTTPError

    from cluster import hfstore

    response = requests.Response()
    response.status_code = 403

    class Api:
        def upload_file(self, **kwargs):
            raise HfHubHTTPError("403 Forbidden", response=response)

    monkeypatch.setenv("HF_UPLOAD_TOKEN", "secret-token-value")
    monkeypatch.setattr(
        job_module,
        "HfStore",
        lambda workdir, namespace, token=None, **kw: hfstore.HfStore(workdir, namespace, token=token, api=Api()),
    )

    assert _run(job_env) == 1
    assert (job_env.workdir / "failed.marker").is_file()
    assert job_env.popper.validations == []


def test_ok_hf_probe_prints_one_line_and_continues(job_env, monkeypatch, capsys):
    _fake_store(monkeypatch, [])
    monkeypatch.setenv("POPPER_REQUIRE_HF", "1")

    assert _run(job_env) == 0

    captured = capsys.readouterr()
    assert (captured.out + captured.err).count("HF write probe: ok") == 1


def _failing_archive(monkeypatch, workdir):
    from cluster.parallel import ArchiveError

    def fail(out_path, fill):
        raise ArchiveError(workdir / "popper_results_x.tar.gz", "No space left on device", 0.0)

    monkeypatch.setattr(job_module, "write_archive", fail)


def _archive_line(capsys, workdir):
    out = capsys.readouterr().out
    line = next(line for line in out.splitlines() if line.startswith("could not write the archive"))
    assert str(workdir / "popper_results_x.tar.gz") in line
    assert "No space left on device" in line and "0.0 GiB free" in line
    assert f"the bundle in {workdir / 'bundle'} is intact and the next submission resumes from it" in line
    return out


def test_before_stop_survives_an_archive_error_and_keeps_the_exit_code(job_env, monkeypatch, capsys):
    _failing_archive(monkeypatch, job_env.workdir)
    _sigterm_at(job_env, 2)

    code = _run(job_env)

    assert code == 128 + signal.SIGTERM
    assert _archive_line(capsys, job_env.workdir).count("could not write the archive") >= 1
    assert not list(job_env.workdir.glob("popper_results_*.tar.gz"))
    assert (job_env.workdir / "bundle" / "runs.jsonl").is_file()


def test_final_pack_archive_error_prints_the_resume_message_and_keeps_the_exit_code(job_env, monkeypatch, capsys):
    _failing_archive(monkeypatch, job_env.workdir)

    code = _run(job_env)

    assert code == 0
    _archive_line(capsys, job_env.workdir)
    assert not list(job_env.workdir.glob("popper_results_*.tar.gz"))


def test_final_pack_archive_error_with_only_failed_runs_counts_the_attempts_as_progress(job_env, monkeypatch, capsys):
    _failing_validations(job_env)
    _failing_archive(monkeypatch, job_env.workdir)

    code = _run(job_env)

    assert code == 0
    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()
    _archive_line(capsys, job_env.workdir)


def test_archive_outcome_without_any_progress_marks_failed_and_exits_nonzero(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    stale = {"id": "s", "status": "error", "error": store.STALE_MESSAGE, "model_name": "m", "arm": "baseline"}
    store.write_lines(
        bundle / "runs.jsonl", [{**stale, "task": "t", "hypothesis": "h", "replicate": 0, "permuted": False}]
    )
    before = job_module._standing(bundle)

    assert job_module._archive_outcome(tmp_path, bundle, before, 0) == 1
    assert (tmp_path / job_module.FAILED_MARKER).is_file()


def test_before_stop_archive_error_on_a_signal_without_a_new_completed_run_writes_no_marker(
    job_env, monkeypatch, capsys
):
    calls = []

    def stop_after_errors(count):
        calls.append(count)
        if count == 2:
            signal.raise_signal(signal.SIGTERM)
        raise RuntimeError("the fake backend gave no analysis")

    job_env.popper.on_validate = staticmethod(stop_after_errors)
    _failing_archive(monkeypatch, job_env.workdir)

    code = _run(job_env)

    assert code == 128 + signal.SIGTERM
    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()
    _archive_line(capsys, job_env.workdir)


def test_before_stop_archive_error_with_progress_leaves_no_failed_marker(job_env, monkeypatch):
    _failing_archive(monkeypatch, job_env.workdir)
    _sigterm_at(job_env, 3)

    code = _run(job_env)

    assert code == 128 + signal.SIGTERM
    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()


def test_final_pack_archive_error_with_progress_keeps_exit_zero_and_no_failed_marker(job_env, monkeypatch):
    _failing_archive(monkeypatch, job_env.workdir)

    assert _run(job_env) == 0
    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()


def test_diagnostics_archive_error_marks_failed_exits_nonzero_and_does_not_raise(job_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)
    _failing_archive(monkeypatch, job_env.workdir)

    code = _run(job_env)

    assert code == 1
    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()
    _archive_line(capsys, job_env.workdir)


def _busy_check(monkeypatch, detail="GPU 0 has 4.0 GiB free but needs 20.0 GiB"):
    result = {"name": "memory", "ok": False, "detail": detail, "retryable": True}
    monkeypatch.setattr(job_module.preflight_module, "check_gpu_memory", lambda job: result)
    return result


def test_preflight_gpu_busy_is_retryable_without_a_failed_marker(job_env, monkeypatch, capsys):
    busy = _busy_check(monkeypatch)
    verdict = {"ok": False, "checks": [{"name": "disk", "ok": True, "detail": "fine"}, busy]}
    monkeypatch.setattr(job_module.preflight_module, "run_preflight", lambda job, workdir, workers=None: verdict)

    code = _run(job_env, skip_preflight=False)

    out = capsys.readouterr().out
    assert code == 1
    assert "next submission will retry" in out
    assert "needs 20.0 GiB" in out
    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()
    assert job_env.popper.validations == []


def test_preflight_failure_that_is_not_only_the_gpu_memory_still_marks_failed(job_env, monkeypatch, capsys):
    busy = _busy_check(monkeypatch)
    other = {"name": "disk", "ok": False, "detail": "only 1 GiB free"}
    verdict = {"ok": False, "checks": [other, busy]}
    monkeypatch.setattr(job_module.preflight_module, "run_preflight", lambda job, workdir, workers=None: verdict)

    code = _run(job_env, skip_preflight=False)

    assert code == 1
    assert "next submission will retry" not in capsys.readouterr().out
    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()


def test_preflight_memory_failure_without_the_retryable_flag_marks_failed(job_env, monkeypatch):
    check = {"name": "memory", "ok": False, "detail": "the model does not fit this GPU"}
    verdict = {"ok": False, "checks": [check]}
    monkeypatch.setattr(job_module.preflight_module, "run_preflight", lambda job, workdir, workers=None: verdict)

    assert _run(job_env, skip_preflight=False) == 1
    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()
