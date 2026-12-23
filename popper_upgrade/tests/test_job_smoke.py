import contextlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import popper_upgrade.run as run_module
from cluster import hfstore, resources, store, worker
from cluster import job as job_module
from popper_upgrade.serving.usage import UsageCounter
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.fakes import FakeEmbedder, FakeExtractor, write_job
from popper_upgrade.tests.test_hfstore import FakeApi

TRAIN = ["train one", "train two", "train three"]
BASE_ID = "snap-1"
NAMESPACE = f"smoke-{BASE_ID}"


class KeptApi(FakeApi):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.blobs = {}
        self.fail_downloads = False

    def upload_file(self, *, path_or_fileobj, path_in_repo, **kwargs):
        super().upload_file(path_or_fileobj=path_or_fileobj, path_in_repo=path_in_repo, **kwargs)
        self.blobs[path_in_repo] = (
            path_or_fileobj if isinstance(path_or_fileobj, bytes) else Path(path_or_fileobj).read_bytes()
        )

    def delete_file(self, path_in_repo, repo_id, **kwargs):
        super().delete_file(path_in_repo, repo_id, **kwargs)
        self.blobs.pop(path_in_repo, None)

    def hf_hub_download(self, repo_id, filename, *, repo_type=None, local_dir=None, **kwargs):
        if self.fail_downloads:
            raise ConnectionError("download refused")
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.blobs[filename])
        return str(target)


def _plan(workers):
    return resources.WorkerPlan(workers, workers, workers, 16, 64 * resources.GIB, False, "fits")


@pytest.fixture
def smoke_env(job_env, monkeypatch):
    skill = Skill("x", "compare groups", "template", "", "social science", "train one")
    monkeypatch.setattr(run_module, "SkillExtractor", lambda llm, **kwargs: FakeExtractor([skill]))
    job = write_job(
        job_env.tmp_path / "jobs" / "real",
        name="real",
        arms=("baseline", "skills", "skills_reviewer"),
        train=TRAIN,
        replicates=3,
    )
    spawned = []

    def popen(command, **kwargs):
        spawned.append(command)
        code = worker.main(command[3:])
        return SimpleNamespace(pid=9000 + len(spawned), returncode=code, poll=lambda: code)

    @contextlib.contextmanager
    def attach(model, upstream_port=None):
        counter = UsageCounter()
        counter.port = 4321
        yield counter

    original = job_module.build_parallel
    monkeypatch.setattr(
        job_module,
        "build_parallel",
        lambda *args, **kwargs: original(*args, dispatcher_options={"popen": popen, "poll_s": 0}, **kwargs),
    )
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: _plan(requested))
    monkeypatch.setattr(job_module, "parallel_probe", lambda *args: None)
    monkeypatch.setattr(worker, "Embedder", FakeEmbedder)
    monkeypatch.setattr(worker, "server_responding", lambda port: True)
    monkeypatch.setattr(worker, "attach_serving", attach)
    monkeypatch.setattr(worker.common, "_export_serving_environment", lambda counter, model: None)
    api = KeptApi()
    monkeypatch.setattr(job_module, "FINAL_FLUSH_S", 1)
    monkeypatch.setenv("HF_UPLOAD_TOKEN", "secret-token-value")
    monkeypatch.setattr(
        job_module,
        "HfStore",
        lambda workdir, namespace, token=None, **kw: hfstore.HfStore(
            workdir, namespace, token=token, api=api, sleep=lambda s: time.sleep(0.01)
        ),
    )
    return SimpleNamespace(
        job=job, job_dir=job["dir"], workdir=job_env.tmp_path / "smoke", spawned=spawned, api=api, popper=job_env.popper
    )


def _smoke(env, workers=2, **kwargs):
    kwargs.setdefault("skip_preflight", True)
    return job_module.run_smoke(env.workdir, workers=workers, name=env.job_dir, **kwargs)


def _verdicts(out):
    return [line for line in out.splitlines() if line.startswith("SMOKE ")]


def _phase_rows(workdir):
    bundle = workdir / "bundle"
    phases = store.experiment_phases(bundle)
    rows = store.final_runs(bundle)
    return (
        [row for row in rows if store.run_phase(row, phases) == store.LEARN],
        [row for row in rows if store.run_phase(row, phases) == store.EVALUATE],
    )


def test_smoke_runs_one_learn_two_tests_on_two_workers(smoke_env, capsys):
    assert _smoke(smoke_env) == 0

    out = capsys.readouterr().out
    assert _verdicts(out) == ["SMOKE PASS"]
    learn, tests = _phase_rows(smoke_env.workdir)
    assert [row["status"] for row in learn] == ["completed"]
    assert sorted((row["arm"], row["status"]) for row in tests) == [("baseline", "completed"), ("skills", "completed")]
    assert [row["hypothesis"] for row in learn] == [TRAIN[0]]
    assert len(smoke_env.spawned) == 2
    assert all(command[command.index("--examples-per-task") + 1] == "1" for command in smoke_env.spawned)
    assert all(command[command.index("--replicates") + 1] == "1" for command in smoke_env.spawned)
    archive = sorted(smoke_env.workdir.glob("popper_results_*.tar.gz"))[-1]
    assert out.strip().splitlines()[-1] == f"Archive: {archive.resolve()}"
    assert (smoke_env.workdir / "done.marker").is_file()


def test_smoke_uses_a_derived_job_and_never_touches_the_real_one(smoke_env):
    before = {path.name: path.read_bytes() for path in Path(smoke_env.job_dir).iterdir()}

    assert _smoke(smoke_env) == 0

    assert {path.name: path.read_bytes() for path in Path(smoke_env.job_dir).iterdir()} == before
    derived = next(smoke_env.workdir.glob("*/job.json")).parent
    spec = json.loads((derived / "spec.json").read_text(encoding="utf-8"))
    assert spec["arms"] == ["baseline", "skills"]
    assert spec["source"]["train_hypotheses"] == TRAIN[:1]
    assert spec["popper"]["max_num_of_tests"] == 1
    meta = json.loads((derived / "job.json").read_text(encoding="utf-8"))
    assert meta["hf_namespace"] == NAMESPACE
    assert Path(meta["snapshot"]) == Path(smoke_env.job_dir) / "snapshot.json"


def test_smoke_namespace_never_matches_the_real_round(smoke_env):
    assert _smoke(smoke_env) == 0

    uploaded = smoke_env.api.uploaded
    assert uploaded and all(path.startswith(f"{NAMESPACE}/") for path in uploaded)
    assert not [path for path in uploaded if path.startswith(f"{BASE_ID}/")]
    assert {path.split("/", 1)[1].split("/")[0] for path in uploaded} == {"parts", "archives", "learn.tar.gz", "probe"}
    assert sorted(smoke_env.api.deleted) == sorted(path for path in uploaded if "/probe/" in path)
    parts = [path for path in uploaded if "/parts/" in path]
    assert len(parts) == 3 and len([path for path in parts if "/parts/curation-" in path]) == 1


def test_smoke_restores_from_hf_after_bundle_deleted_and_starts_nothing(smoke_env, capsys):
    assert _smoke(smoke_env) == 0

    out = capsys.readouterr().out
    assert "bundle deleted" in out and "restored 3 runs from Hugging Face and started 0 new" in out
    assert "ALL DONE" in out
    assert len(smoke_env.spawned) == 2
    assert len(smoke_env.popper.validations) == 3
    assert not list((smoke_env.workdir / "bundle").glob(".merge_*"))
    assert len(store.merged_runs(smoke_env.workdir / "bundle")) == 3


def test_smoke_without_a_token_skips_hf_reports_it_and_passes(smoke_env, monkeypatch, capsys):
    monkeypatch.delenv("HF_UPLOAD_TOKEN")

    assert _smoke(smoke_env) == 0

    out = capsys.readouterr().out
    assert _verdicts(out) == ["SMOKE PASS"]
    assert "HF steps skipped: no Hugging Face upload token" in out
    assert smoke_env.api.uploaded == []
    assert (smoke_env.workdir / "bundle" / "runs.jsonl").is_file()


def test_smoke_finds_a_token_that_sits_only_in_the_parent_of_its_workdir(smoke_env, monkeypatch, capsys):
    monkeypatch.delenv("HF_UPLOAD_TOKEN")
    (smoke_env.workdir.parent / "hf_upload_token.txt").write_text("parent-token-value", encoding="utf-8")

    assert _smoke(smoke_env) == 0

    captured = capsys.readouterr()
    assert _verdicts(captured.out) == ["SMOKE PASS"]
    assert "HF steps skipped" not in captured.out
    assert "bundle deleted" in captured.out
    assert smoke_env.api.uploaded
    assert "parent-token-value" not in captured.out + captured.err
    assert f"{smoke_env.workdir.parent.resolve()}: found hf_upload_token.txt" in captured.err


def test_smoke_keeps_the_parent_hf_home_and_makes_no_second_download_dir(smoke_env, monkeypatch, capsys):
    parent_home = smoke_env.workdir.parent / "parent_hf"
    parent_home.mkdir()
    monkeypatch.setenv("HF_HOME", str(parent_home))
    seen = []
    original = job_module.apply_hf_home
    monkeypatch.setattr(job_module, "apply_hf_home", lambda *args, **kwargs: seen.append(original(*args, **kwargs)))

    assert _smoke(smoke_env) == 0

    assert seen and set(seen) == {parent_home.resolve()}
    assert os.environ["HF_HOME"] == str(parent_home.resolve())
    assert not (smoke_env.workdir / "hf_cache").exists()
    assert _verdicts(capsys.readouterr().out) == ["SMOKE PASS"]


@pytest.mark.parametrize("step", ["resources", "run", "hf upload", "restore"])
def test_smoke_reports_failing_step(smoke_env, monkeypatch, capsys, step):
    if step == "resources":
        refusal = resources.WorkerPlan(2, 1, 0, 2, 0, True, "too small")
        monkeypatch.setattr(job_module, "plan_workers", lambda requested: refusal)
    if step == "run":
        monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)
    if step == "hf upload":
        smoke_env.api.fail_times = 10**6
    if step == "restore":
        smoke_env.api.fail_downloads = True

    assert _smoke(smoke_env) == 1

    assert _verdicts(capsys.readouterr().out) == [f"SMOKE FAIL: {step}"]


def test_smoke_failure_after_the_run_still_names_the_archive(smoke_env, capsys):
    smoke_env.api.fail_times = 10**6

    assert _smoke(smoke_env) == 1

    lines = capsys.readouterr().out.strip().splitlines()
    archive = sorted(smoke_env.workdir.glob("popper_results_*.tar.gz"))[-1]
    assert lines[-1] == f"Archive: {archive.resolve()}"
    assert len(_verdicts("\n".join(lines))) == 1


def test_smoke_refuses_when_fewer_workers_fit_than_requested(smoke_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: _plan(1))

    assert _smoke(smoke_env) == 1

    assert _verdicts(capsys.readouterr().out) == ["SMOKE FAIL: resources"]
    assert smoke_env.spawned == []


def test_cli_smoke_defaults_and_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(job_module, "run_smoke", lambda **kwargs: calls.append(kwargs) or 0)

    assert job_module.main(["smoke"]) == 0
    assert job_module.main(["smoke", "--workdir", "x", "--workers", "3", "--skip-preflight"]) == 0

    assert calls == [
        {"workdir": "smoke", "workers": 2, "skip_preflight": False},
        {"workdir": "x", "workers": 3, "skip_preflight": True},
    ]


def test_smoke_passes_its_workers_to_preflight(smoke_env, monkeypatch):
    seen = []

    def spy(job, workdir, workers=None):
        seen.append(workers)
        return {"ok": True, "checks": []}

    monkeypatch.setattr(job_module.preflight_module, "run_preflight", spy)

    assert _smoke(smoke_env, skip_preflight=False) == 0

    assert seen == [2, 2]


def _failing_runs(env):
    def fail(count):
        raise RuntimeError("the fake backend gave no analysis")

    env.popper.on_validate = staticmethod(fail)


def test_smoke_in_fake_mode_accepts_recorded_runs_that_did_not_complete(smoke_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "_fake_backend", lambda: True)
    _failing_runs(smoke_env)

    assert _smoke(smoke_env) == 0

    out = capsys.readouterr().out
    assert _verdicts(out) == ["SMOKE PASS"]
    assert "the fake backend records runs without completing them" in out
    learn, tests = _phase_rows(smoke_env.workdir)
    assert [row["status"] for row in [*learn, *tests]] == ["error"] * 3
    assert sorted(row["arm"] for row in tests) == ["baseline", "skills"]


def test_smoke_in_fake_mode_still_rejects_runs_that_were_never_recorded(smoke_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "_fake_backend", lambda: True)
    monkeypatch.setattr(job_module, "_smoke_phase_runs", lambda bundle: ([], []))

    assert _smoke(smoke_env) == 1

    assert _verdicts(capsys.readouterr().out) == ["SMOKE FAIL: merge"]


def test_smoke_with_a_real_backend_requires_completed_runs(smoke_env, monkeypatch, capsys):
    monkeypatch.setattr(job_module, "_fake_backend", lambda: False)
    _failing_runs(smoke_env)

    assert _smoke(smoke_env) == 1

    out = capsys.readouterr().out
    assert _verdicts(out) == ["SMOKE FAIL: run"]
    assert "no completed run after 3 attempts each" in out
    assert "the fake backend gave no analysis" in out
    assert "without completing them" not in out


def test_smoke_limits_gender_test_examples_through_the_explicit_parameter(smoke_env, monkeypatch):
    seen = []
    original = job_module.run_experiment_job
    monkeypatch.setattr(
        job_module, "run_experiment_job", lambda *args, **kwargs: seen.append(kwargs) or original(*args, **kwargs)
    )

    assert _smoke(smoke_env) == 0

    assert seen and {kwargs["test_examples_limit"] for kwargs in seen} == {1}
