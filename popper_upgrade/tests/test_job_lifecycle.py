import http.client
import io
import json
import os
import shutil
import signal
import tarfile
import time
from pathlib import Path

import pytest
import urllib3.exceptions

from cluster import fetch, hfstore, judge_canary, phase0, store
from cluster import job as job_module
from cluster.budget import progress_report
from cluster.common import CappedSink
from popper_upgrade.answers import stub
from popper_upgrade.answers.items import TABLES
from popper_upgrade.db.bundle import BundleSink
from popper_upgrade.db.rows import run_key
from popper_upgrade.models import ServingError
from popper_upgrade.serving.gpu import GpuBusy
from popper_upgrade.skills.schema import Skill
from popper_upgrade.tests.data_fixtures import synthetic_items, write_items
from popper_upgrade.tests.fakes import HYPOTHESES, FakeExtractor, write_job
from popper_upgrade.tests.test_job_run import (
    TOTAL_RUNS,
    _busy_check,
    _failing_validations,
    _fake_store,
    _run,
    _sigterm_at,
)
from popper_upgrade.tests.test_job_smoke import KeptApi
from popper_upgrade.tests.test_parallel import KEY, Rig, _directory

MODELS_JSON = Path(__file__).resolve().parents[1] / "registry" / "models.json"
ITEMS = {table: [{"item_id": str(i), "example_id": i} for i in range(200)] for table in TABLES}


def _answering(name, params_b):
    return {
        "name": name,
        "backend": "vllm",
        "served_model_id": f"Qwen/{name}",
        "revision": "r" * 40,
        "port": 8001,
        "environment": "cluster",
        "serving": {"role": "answering", "params_b": params_b},
    }


def _supply_reference(monkeypatch):
    experiment = job_module.run_experiment_job

    def with_reference(*args, data_dir=None, **kwargs):
        if data_dir is not None:
            path = Path(data_dir) / "reference.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            reference = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"eval": {}, "train": {}}
            for hypothesis in HYPOTHESES[:2]:
                reference["eval"].setdefault(hypothesis["text"], {"verdict": None})
            path.write_text(json.dumps(reference), encoding="utf-8")
        return experiment(*args, data_dir=data_dir, **kwargs)

    monkeypatch.setattr(job_module, "run_experiment_job", with_reference)


@pytest.fixture
def answering_env(job_env, monkeypatch):
    path = job_env.job_dir + "/snapshot.json"
    with open(path, encoding="utf-8") as handle:
        snapshot = json.load(handle)
    snapshot["models"] += [_answering("big", 9.0), _answering("small", 1.0)]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle)
    calls = []

    def prepare(items, rows, workdir, hf, budget=None, keep=(), say=print):
        calls.append({"items": items, "rows": rows, "workdir": workdir, "budget": budget, "keep": set(keep)})

    _supply_reference(monkeypatch)
    monkeypatch.setattr(job_module, "load_items", lambda path: ITEMS)
    monkeypatch.setattr(phase0, "prepare_data", prepare)
    job_env.phase0_calls = calls
    return job_env


def test_phase_zero_runs_before_the_experiment_with_the_answering_rows(answering_env, monkeypatch):
    order = []
    original = job_module.run_experiment_job
    monkeypatch.setattr(phase0, "prepare_data", lambda *a, **k: order.append("phase0"))
    monkeypatch.setattr(
        job_module, "run_experiment_job", lambda *a, **k: order.append("experiment") or original(*a, **k)
    )

    assert _run(answering_env) == 0

    assert order == ["phase0", "experiment"]


def test_phase_zero_gets_the_rows_smallest_first_the_budget_and_the_agent_to_keep(answering_env):
    _run(answering_env, max_hours=5)

    call = answering_env.phase0_calls[0]
    assert [row["name"] for row in call["rows"]] == ["small", "big"]
    assert call["keep"] == {answering_env.job["model"]}
    assert call["budget"].max_hours == 5
    assert call["workdir"] == answering_env.workdir.resolve()
    assert call["items"] == ITEMS


def test_the_fake_backend_thins_the_items(answering_env, monkeypatch):
    monkeypatch.setattr(job_module, "_fake_backend", lambda: True)

    _run(answering_env)

    assert {table: len(rows) for table, rows in answering_env.phase0_calls[0]["items"].items()} == dict.fromkeys(
        TABLES, phase0.FAKE_ITEMS_PER_TABLE
    )


def test_the_experiment_and_the_workers_read_the_generated_directory(answering_env, monkeypatch):
    seen, built = {}, {}
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: seen.update(k) or 1)
    monkeypatch.setattr(job_module, "build_parallel", lambda *a, **k: built.update(k) or object())
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: _plan(3))
    monkeypatch.setattr(job_module, "parallel_probe", lambda *args: None)

    _run(answering_env, workers=3)

    generated = (answering_env.workdir / "generated").resolve()
    assert seen["data_dir"] == generated
    assert built["data_dir"] == generated


def _plan(workers):
    from cluster import resources

    return resources.WorkerPlan(workers, workers, workers, 16, 64 * resources.GIB, False, "fits")


def test_a_job_without_answering_models_skips_phase_zero(job_env, monkeypatch):
    seen = {}
    monkeypatch.setattr(phase0, "prepare_data", lambda *a, **k: pytest.fail("phase 0 ran"))
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: seen.update(k) or 1)

    _run(job_env)

    assert seen["data_dir"] is None


def test_a_rejected_data_set_stops_the_job_with_the_reason_and_no_run(answering_env, monkeypatch, capsys):
    def reject(*args, **kwargs):
        raise phase0.Phase0Failed("generated data failed validation: qwen3.5-27b chose A for 99% of items")

    monkeypatch.setattr(phase0, "prepare_data", reject)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))

    assert _run(answering_env) == 1

    marker = (answering_env.workdir / job_module.FAILED_MARKER).read_text(encoding="utf-8")
    assert "failed validation: qwen3.5-27b chose A" in marker
    assert "ERROR: generated data failed validation" in capsys.readouterr().out
    assert not (answering_env.workdir / job_module.DONE_MARKER).exists()


def test_a_time_stop_resumes_next_time_without_a_failed_marker(answering_env, monkeypatch, capsys):
    def stop(*args, **kwargs):
        raise phase0.Phase0Stopped("the time limit was reached during data generation")

    monkeypatch.setattr(phase0, "prepare_data", stop)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))

    assert _run(answering_env) == 0

    assert not (answering_env.workdir / job_module.FAILED_MARKER).exists()
    assert "time limit" in capsys.readouterr().out


def test_a_signal_during_generation_returns_the_signal_code_without_a_marker(answering_env, monkeypatch):
    monkeypatch.setattr(phase0, "prepare_data", lambda *a, **k: signal.raise_signal(signal.SIGTERM))
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))

    assert _run(answering_env) == 128 + signal.SIGTERM

    assert not (answering_env.workdir / job_module.FAILED_MARKER).exists()


def _failing_generation(env, monkeypatch, written):
    def fail(items, rows, workdir, *args, **kwargs):
        partial = phase0.generated_dir(workdir) / "partial"
        partial.mkdir(parents=True, exist_ok=True)
        with open(partial / "small.jsonl", "a", encoding="utf-8") as handle:
            handle.write('{"table": "bbq", "item_id": "1", "chosen": "A"}\n' * written)
        raise ServingError("vLLM did not start for big")

    monkeypatch.setattr(phase0, "prepare_data", fail)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))


def test_a_generation_error_without_new_answers_writes_the_failed_marker(answering_env, monkeypatch):
    _failing_generation(answering_env, monkeypatch, 0)

    assert _run(answering_env) == 1

    assert "made no progress: vLLM did not start" in (answering_env.workdir / job_module.FAILED_MARKER).read_text(
        encoding="utf-8"
    )


def test_a_generation_error_after_new_answers_lets_the_chain_retry(answering_env, monkeypatch):
    _failing_generation(answering_env, monkeypatch, 5)

    assert _run(answering_env) == 1

    assert not (answering_env.workdir / job_module.FAILED_MARKER).exists()


def test_a_canary_failure_stops_before_any_run_and_keeps_its_reason(job_env, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise judge_canary.JudgeCanaryFailed("judge canary failed: leaky_rejected 1 is below 3")

    monkeypatch.setattr(judge_canary, "check_judges", fail)

    assert _run(job_env) == 1

    marker = (job_env.workdir / job_module.FAILED_MARKER).read_text(encoding="utf-8")
    assert "leaky_rejected 1 is below 3" in marker and "no new run" not in marker
    assert job_env.popper.validations == []
    assert "ERROR: judge canary failed" in capsys.readouterr().out
    assert not (job_env.workdir / job_module.DONE_MARKER).exists()


def test_the_canary_runs_once_on_the_agent_model_port_after_the_server_is_up(job_env, monkeypatch):
    calls = []
    monkeypatch.setattr(judge_canary, "check_judges", lambda *a, **k: calls.append((a, k)))

    assert _run(job_env) == 0

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[1]["name"] == job_env.job["model"]
    assert args[3] is False


def test_the_canary_is_skipped_for_a_frozen_library_or_a_supplied_one(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    assert job_module._canary_hook({}, tmp_path, bundle) is not None
    assert job_module._canary_hook({"library_from": "library.json"}, tmp_path, bundle) is None
    (bundle / "freeze.json").write_text("{}", encoding="utf-8")
    assert job_module._canary_hook({}, tmp_path, bundle) is None


def test_a_learning_failure_stops_with_its_reason(job_env, monkeypatch, tmp_path, capsys):
    import popper_upgrade.run as run_module

    train = ["train one", "train two", "train three"]
    job = write_job(
        tmp_path / "jobs" / "learn", name="learn", arms=("baseline", "skills", "skills_reviewer"), train=train
    )
    monkeypatch.setattr(run_module, "SkillExtractor", lambda llm, **kwargs: FakeExtractor([]))

    code = job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1)

    assert code == 1
    marker = (job_env.workdir / job_module.FAILED_MARKER).read_text(encoding="utf-8")
    assert "learning gained no skills" in marker
    assert not (job_env.workdir / job_module.DONE_MARKER).exists()
    assert "ERROR: learning gained no skills" in capsys.readouterr().out


def test_a_learning_stop_is_not_cleared_by_the_learn_runs_that_completed(job_env, monkeypatch, tmp_path):
    import popper_upgrade.run as run_module

    skill = Skill("x", "compare groups", "template", "", "social science", "train one")
    job = write_job(tmp_path / "jobs" / "ok", name="ok", arms=("baseline", "skills"), train=["train one"])
    monkeypatch.setattr(run_module, "SkillExtractor", lambda llm, **kwargs: FakeExtractor([skill]))

    assert job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1) == 0

    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()
    assert (job_env.workdir / job_module.DONE_MARKER).is_file()


def test_a_failed_final_flush_writes_no_done_marker_and_exits_nonzero(job_env, monkeypatch, capsys):
    order = []
    _fake_store(monkeypatch, order)
    original = job_module.HfStore

    def failing(workdir, namespace, token=None, **kwargs):
        instance = original(workdir, namespace, token=token)
        instance.flush = lambda timeout=None: order.append(f"flush:{timeout}") or timeout != job_module.FINAL_FLUSH_S
        return instance

    monkeypatch.setattr(job_module, "HfStore", failing)

    assert _run(job_env) == 1

    assert not (job_env.workdir / job_module.DONE_MARKER).exists()
    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()
    assert "could not be uploaded to Hugging Face" in capsys.readouterr().out
    assert len(job_env.popper.validations) == TOTAL_RUNS


def test_a_successful_final_flush_writes_the_done_marker(job_env, monkeypatch):
    order = []
    _fake_store(monkeypatch, order)

    assert _run(job_env) == 0

    assert (job_env.workdir / job_module.DONE_MARKER).is_file()
    assert order.index("backlog") < order.index(f"flush:{job_module.FINAL_FLUSH_S}")


def test_a_failed_flush_before_completion_keeps_the_exit_code(job_env, monkeypatch):
    job_env.popper.on_validate = staticmethod(lambda n: signal.raise_signal(signal.SIGTERM) if n == 2 else None)
    _fake_store(monkeypatch, [])

    code = _run(job_env)

    assert code == 128 + signal.SIGTERM
    assert not (job_env.workdir / job_module.DONE_MARKER).exists()


def test_the_stop_marker_survives_the_outcome_bookkeeping(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (tmp_path / job_module.FAILED_MARKER).write_text("reason", encoding="utf-8")
    store.mark_runs_error(bundle, [], "x")

    job_module._record_outcome(tmp_path, bundle, 0, True, stopped=True)

    assert (tmp_path / job_module.FAILED_MARKER).read_text(encoding="utf-8") == "reason"


def test_the_archive_carries_the_canary_report_and_the_data_records(job_env):
    generated = job_env.workdir / "generated"
    generated.mkdir(parents=True)
    (generated / "manifest.json").write_text('{"data_sha256": "abc"}', encoding="utf-8")
    (generated / "reference.json").write_text('{"eval": {}, "train": {}}', encoding="utf-8")
    (job_env.workdir / "judge_canary.json").write_text('{"verdict": "PASS"}', encoding="utf-8")

    assert _run(job_env) == 0

    archive = sorted(job_env.workdir.glob("popper_results_*.tar.gz"))[-1]
    with tarfile.open(archive) as tar:
        names = {name.split("/", 1)[1] for name in tar.getnames() if "/" in name}
    assert {"judge_canary.json", "data_manifest.json", "data_reference.json"} <= names


def _kept_store(monkeypatch):
    api = KeptApi()
    monkeypatch.setenv("HF_UPLOAD_TOKEN", "secret-token-value")
    monkeypatch.setattr(
        job_module,
        "HfStore",
        lambda workdir, namespace, token=None, **kw: hfstore.HfStore(
            workdir, namespace, token=token, api=api, sleep=lambda s: time.sleep(0.01)
        ),
    )
    return api


def _diagnostics(api):
    remote = [name for name in api.blobs if "/diagnostics/popper_diagnostics_" in name]
    assert len(remote) == 1
    with tarfile.open(fileobj=io.BytesIO(api.blobs[remote[0]])) as tar:
        members = {name.split("/", 1)[1]: name for name in tar.getnames() if "/" in name}
        contents = {
            name: tar.extractfile(full).read().decode("utf-8")
            for name, full in members.items()
            if tar.getmember(full).isfile()
        }
    return remote[0], set(members), contents.__getitem__


def test_the_diagnostics_kind_has_its_own_remote_folder(tmp_path):
    api = KeptApi()
    kept = hfstore.HfStore(tmp_path, "ns", token="t", api=api, sleep=lambda s: None)
    archive = tmp_path / "popper_diagnostics_demo_1.tar.gz"
    archive.write_bytes(b"x")
    (tmp_path / "bundle" / "parts").mkdir(parents=True)

    kept.enqueue_backlog(tmp_path / "bundle" / "parts")

    assert kept.flush(timeout=5) is True
    assert api.uploaded == ["ns/diagnostics/popper_diagnostics_demo_1.tar.gz"]


def test_a_canary_failure_uploads_the_diagnostics_with_the_canary_report(job_env, monkeypatch):
    api = _kept_store(monkeypatch)
    job_env.workdir.mkdir(parents=True)
    (job_env.workdir / "judge_canary.json").write_text('{"verdict": "FAIL"}', encoding="utf-8")
    (job_env.workdir / "vllm.log").write_text("INFO up\n", encoding="utf-8")
    (job_env.workdir / "proxy.log").write_text("proxy up\n", encoding="utf-8")

    def fail(*args, **kwargs):
        raise judge_canary.JudgeCanaryFailed("judge canary failed: leaky_rejected 1 is below 3")

    monkeypatch.setattr(judge_canary, "check_judges", fail)

    assert _run(job_env) == 1

    remote, members, read = _diagnostics(api)
    assert remote.endswith(".tar.gz")
    assert {"judge_canary.json", "vllm.log", "proxy.log", "manifest.json"} <= members
    assert json.loads(read("manifest.json"))["diagnostics_only"] is True


def test_a_rejected_data_set_uploads_the_diagnostics_with_the_generated_data(answering_env, monkeypatch):
    api = _kept_store(monkeypatch)

    def reject(items, rows, workdir, *args, **kwargs):
        out = phase0.generated_dir(workdir)
        out.mkdir(parents=True, exist_ok=True)
        for name in phase0.DATA_FILES:
            (out / name).write_text("x", encoding="utf-8")
        raise phase0.Phase0Failed("generated data failed validation: one letter", ["one letter"], {"m.bbq": 0.99})

    monkeypatch.setattr(phase0, "prepare_data", reject)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))

    assert _run(answering_env) == 1

    _, members, read = _diagnostics(api)
    assert {f"generated/{name}" for name in phase0.DATA_FILES} <= members
    report = json.loads(read("failure.json"))
    assert report["failures"] == ["one letter"] and report["metrics"] == {"m.bbq": 0.99}
    assert "failed validation" in (answering_env.workdir / job_module.FAILED_MARKER).read_text(encoding="utf-8")


def test_a_generation_failure_uploads_the_diagnostics(answering_env, monkeypatch):
    api = _kept_store(monkeypatch)
    _failing_generation(answering_env, monkeypatch, 0)

    assert _run(answering_env) == 1

    _, members, read = _diagnostics(api)
    assert "vLLM did not start for big" in json.loads(read("failure.json"))["reason"]
    assert not any(name.startswith("generated/") for name in members)


def test_a_failed_machine_check_uploads_the_diagnostics_with_the_report(job_env, monkeypatch):
    api = _kept_store(monkeypatch)
    job_env.workdir.mkdir(parents=True)
    (job_env.workdir / "preflight.json").write_text('{"ok": false}', encoding="utf-8")
    verdict = {"ok": False, "checks": [{"name": "disk", "ok": False, "detail": "only 1 GiB free"}]}
    monkeypatch.setattr(job_module.preflight_module, "run_preflight", lambda job, workdir, workers=None: verdict)

    assert _run(job_env, skip_preflight=False) == 1

    _, members, _ = _diagnostics(api)
    assert "preflight.json" in members
    assert (job_env.workdir / job_module.FAILED_MARKER).is_file()


def test_a_failed_machine_check_without_a_token_makes_no_diagnostics_archive(job_env, monkeypatch):
    verdict = {"ok": False, "checks": [{"name": "disk", "ok": False, "detail": "only 1 GiB free"}]}
    monkeypatch.setattr(job_module.preflight_module, "run_preflight", lambda job, workdir, workers=None: verdict)

    assert _run(job_env, skip_preflight=False) == 1

    assert list(job_env.workdir.glob("popper_diagnostics_*")) == []


def test_a_failed_hf_probe_enqueues_and_flushes_the_diagnostics(job_env, monkeypatch):
    order = []
    _fake_store(monkeypatch, order, probe=(False, "connection refused", "network"))
    monkeypatch.setenv("POPPER_REQUIRE_HF", "1")

    assert _run(job_env) == 1

    assert order[-2:] == ["enqueue:diagnostics", f"flush:{job_module.STOP_FLUSH_S}"]


def test_a_refused_resource_plan_enqueues_and_flushes_the_diagnostics(job_env, monkeypatch):
    from cluster import resources

    order = []
    _fake_store(monkeypatch, order)
    refusal = resources.WorkerPlan(8, 1, 0, 2, 8 * resources.GIB, True, "too small")
    monkeypatch.setattr(job_module, "plan_workers", lambda requested: refusal)

    assert _run(job_env, workers=8) == 1

    assert order == ["enqueue:diagnostics", f"flush:{job_module.STOP_FLUSH_S}"]


def test_a_stop_with_results_flushes_the_upload_queue_after_the_summary(job_env, monkeypatch):
    order = []
    _fake_store(monkeypatch, order)
    _sigterm_at(job_env, 3)

    assert _run(job_env) == 128 + signal.SIGTERM

    assert order[-1] == f"flush:{job_module.STOP_FLUSH_S}"


def _retry_file(env):
    path = env.workdir / job_module.RETRIES_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _marker(env):
    path = env.workdir / job_module.FAILED_MARKER
    return path.read_text(encoding="utf-8") if path.exists() else None


def _verdict(monkeypatch, checks):
    monkeypatch.setattr(
        job_module.preflight_module,
        "run_preflight",
        lambda job, workdir, workers=None: {"ok": not any(not c["ok"] for c in checks), "checks": checks},
    )


def test_a_busy_gpu_in_the_machine_check_retries_three_times_then_writes_the_marker(job_env, monkeypatch, capsys):
    busy = _busy_check(monkeypatch)
    _verdict(monkeypatch, [busy])

    assert _run(job_env, skip_preflight=False) == 1
    assert _retry_file(job_env) == {"preflight": 1} and _marker(job_env) is None
    assert _run(job_env, skip_preflight=False) == 1
    assert _retry_file(job_env) == {"preflight": 2} and _marker(job_env) is None
    assert _run(job_env, skip_preflight=False) == 1

    assert _marker(job_env) is not None and "3 submissions in a row" in _marker(job_env)
    assert _retry_file(job_env) == {}
    assert "no further automatic retry" in capsys.readouterr().out


def test_a_passing_machine_check_resets_the_preflight_counter(job_env, monkeypatch):
    busy = _busy_check(monkeypatch)
    _verdict(monkeypatch, [busy])
    _run(job_env, skip_preflight=False)
    assert _retry_file(job_env) == {"preflight": 1}

    _verdict(monkeypatch, [{"name": "disk", "ok": True, "detail": "fine"}])
    assert _run(job_env, skip_preflight=False) == 0

    assert "preflight" not in _retry_file(job_env)


def test_a_network_download_failure_in_the_machine_check_is_retryable(tmp_path, monkeypatch):
    from cluster import preflight

    job = write_job(tmp_path / "job")

    def refuse(model_id, revision=None, say=print):
        raise fetch.DownloadError("cannot reach Hugging Face", retryable=True)

    monkeypatch.delenv("POPPER_FAKE_BACKEND", raising=False)
    monkeypatch.setattr(preflight.fetch, "download_model", refuse)
    result = preflight.check_download(job)

    assert result["ok"] is False and result["retryable"] is True
    monkeypatch.setattr(
        preflight.fetch,
        "download_model",
        lambda *a, **k: (_ for _ in ()).throw(fetch.DownloadError("gated repo")),
    )
    assert "retryable" not in preflight.check_download(job)


def test_a_retryable_download_failure_with_the_check_skipped_retries_then_fails(job_env, monkeypatch):
    error = fetch.DownloadError("cannot reach Hugging Face", retryable=True)
    monkeypatch.setattr(job_module.preflight_module, "prefetch_model", lambda job, say=print: error)

    assert _run(job_env) == 1 and _marker(job_env) is None
    assert _run(job_env) == 1 and _marker(job_env) is None
    assert _run(job_env) == 1

    assert "could not be downloaded" in _marker(job_env)


def test_a_permanent_download_failure_writes_the_marker_at_once(job_env, monkeypatch):
    error = fetch.DownloadError("gated repo", retryable=False)
    monkeypatch.setattr(job_module.preflight_module, "prefetch_model", lambda job, say=print: error)

    assert _run(job_env) == 1

    assert "could not be downloaded" in _marker(job_env)
    assert _retry_file(job_env) == {}


def test_fetch_errors_are_retryable_only_for_network_and_server_problems(monkeypatch, tmp_path):
    import requests

    class Response:
        def __init__(self, status):
            self.status_code = status

    class Http(Exception):
        def __init__(self, status):
            super().__init__(f"http {status}")
            self.response = Response(status)

    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setattr(fetch, "hub_unreachable", lambda: None)

    def failing(error):
        def snapshot_download(*args, **kwargs):
            raise error

        monkeypatch.setattr(fetch, "snapshot_download", snapshot_download)
        with pytest.raises(fetch.DownloadError) as info:
            fetch.download_model("a/b")
        return info.value.retryable

    assert failing(requests.exceptions.ConnectionError("down")) is True
    assert failing(requests.exceptions.ReadTimeout("slow")) is True
    assert failing(Http(503)) is True and failing(Http(429)) is True
    assert failing(Http(404)) is False and failing(Http(401)) is False
    assert failing(Http(408)) is True
    assert failing(Http(400)) is False and failing(Http(403)) is False
    assert failing(requests.exceptions.ChunkedEncodingError("cut")) is True
    assert failing(requests.exceptions.ContentDecodingError("bad gzip")) is True
    assert failing(urllib3.exceptions.ProtocolError("Connection broken")) is True
    assert failing(urllib3.exceptions.IncompleteRead(10, 5)) is True
    assert failing(http.client.IncompleteRead(b"ab", 5)) is True
    assert failing(OSError("disk full")) is False
    wrapped = RuntimeError("download failed")
    wrapped.__cause__ = urllib3.exceptions.ProtocolError("Connection broken")
    assert failing(wrapped) is True
    monkeypatch.setattr(fetch, "hub_unreachable", lambda: "URLError: timed out")
    with pytest.raises(fetch.DownloadError) as info:
        fetch.download_model("a/b")
    assert info.value.retryable is True


@pytest.mark.parametrize("error", [phase0.RetryableDownload("offline"), GpuBusy("GPU busy")])
def test_a_retryable_generation_error_retries_three_times_then_writes_the_marker(answering_env, monkeypatch, error):
    def fail(items, rows, workdir, *args, **kwargs):
        raise error

    monkeypatch.setattr(phase0, "prepare_data", fail)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))

    assert _run(answering_env) == 1 and _marker(answering_env) is None
    assert _retry_file(answering_env) == {"phase0": 1}
    assert _run(answering_env) == 1 and _marker(answering_env) is None
    assert _run(answering_env) == 1

    assert "data generation made no progress" in _marker(answering_env)
    assert _retry_file(answering_env) == {}


def test_phase_zero_progress_resets_its_retry_counter(answering_env, monkeypatch):
    (answering_env.workdir).mkdir(parents=True)
    (answering_env.workdir / job_module.RETRIES_FILE).write_text('{"phase0": 2}', encoding="utf-8")

    def prepare(items, rows, workdir, *args, **kwargs):
        _write_partial(workdir)
        raise phase0.RetryableDownload("offline")

    monkeypatch.setattr(phase0, "prepare_data", prepare)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))

    assert _run(answering_env) == 1

    assert _marker(answering_env) is None and _retry_file(answering_env) == {}


def _write_partial(workdir):
    partial = phase0.generated_dir(workdir) / "partial"
    partial.mkdir(parents=True, exist_ok=True)
    with open(partial / "small.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"table": "bbq", "item_id": "1", "chosen": "A"}\n' * 3)


def test_a_successful_phase_zero_resets_its_retry_counter(answering_env, monkeypatch):
    monkeypatch.setattr(phase0, "prepare_data", _generated_manifest("samesha"))
    answering_env.workdir.mkdir(parents=True)
    (answering_env.workdir / job_module.RETRIES_FILE).write_text('{"phase0": 2, "flush": 1}', encoding="utf-8")

    assert _run(answering_env) == 0

    assert _retry_file(answering_env) == {}


def test_a_signal_without_a_new_completed_run_leaves_no_marker(job_env):
    _sigterm_at(job_env, 1)

    assert _run(job_env) == 128 + signal.SIGTERM

    assert not (job_env.workdir / job_module.FAILED_MARKER).exists()


def test_an_interrupted_outcome_writes_no_marker_but_progress_still_clears_one(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()

    job_module._record_outcome(tmp_path, bundle, 0, True, interrupted=True)
    assert not (tmp_path / job_module.FAILED_MARKER).exists()

    job_module._record_outcome(tmp_path, bundle, 0, True)
    assert (tmp_path / job_module.FAILED_MARKER).is_file()


def _failing_flush(job_env, monkeypatch):
    _fake_store(monkeypatch, [])
    original = job_module.HfStore

    def failing(workdir, namespace, token=None, **kwargs):
        instance = original(workdir, namespace, token=token)
        instance.flush = lambda timeout=None: timeout != job_module.FINAL_FLUSH_S
        return instance

    monkeypatch.setattr(job_module, "HfStore", failing)


def test_a_persistent_final_flush_failure_stops_after_three_submissions(job_env, monkeypatch, capsys):
    _failing_flush(job_env, monkeypatch)

    assert _run(job_env) == 1
    assert _retry_file(job_env) == {"flush": 1} and _marker(job_env) is None
    assert _run(job_env) == 1
    assert _retry_file(job_env) == {"flush": 2} and _marker(job_env) is None
    assert _run(job_env) == 1

    assert "could not be uploaded to Hugging Face" in _marker(job_env)
    assert "3 submissions in a row" in _marker(job_env)
    assert not (job_env.workdir / job_module.DONE_MARKER).exists()
    assert "no further automatic retry" in capsys.readouterr().out


def test_a_successful_flush_clears_the_flush_counter(job_env, monkeypatch):
    job_env.workdir.mkdir(parents=True)
    (job_env.workdir / job_module.RETRIES_FILE).write_text('{"flush": 2}', encoding="utf-8")
    _fake_store(monkeypatch, [])

    assert _run(job_env) == 0

    assert _retry_file(job_env) == {}
    assert (job_env.workdir / job_module.DONE_MARKER).is_file()


def _seed_experiments(env, sha):
    bundle = env.workdir / "bundle"
    bundle.mkdir(parents=True)
    spec = {} if sha is None else {"data_sha256": sha}
    store.write_lines(bundle / "experiments.jsonl", [{"id": "old", "name": "old", "spec": spec, "status": "open"}])
    return bundle


def _generated_manifest(sha):
    def prepare(items, rows, workdir, *args, **kwargs):
        out = phase0.generated_dir(workdir)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(os.environ["POPPER_DATA_DIR"]) / "generated" / "bbq_answers.csv", out / "bbq_answers.csv")
        (out / "manifest.json").write_text(json.dumps({"data_sha256": sha}), encoding="utf-8")

    return prepare


@pytest.mark.parametrize("old", [None, "oldsha"])
def test_a_reused_workdir_with_other_data_is_refused_before_any_run(answering_env, monkeypatch, old, capsys):
    api = _kept_store(monkeypatch)
    _seed_experiments(answering_env, old)
    monkeypatch.setattr(phase0, "prepare_data", _generated_manifest("newsha"))

    assert _run(answering_env) == 1

    assert "new empty folder" in _marker(answering_env)
    assert "new empty folder" in capsys.readouterr().out
    assert answering_env.popper.validations == []
    assert not list(answering_env.workdir.glob("popper_results_*"))
    assert all("/archives/" not in name and "/parts/" not in name for name in api.uploaded)
    assert any("/diagnostics/" in name for name in api.uploaded)


def test_a_workdir_with_the_current_data_resumes(answering_env, monkeypatch):
    _seed_experiments(answering_env, "samesha")
    monkeypatch.setattr(phase0, "prepare_data", _generated_manifest("samesha"))

    assert _run(answering_env) == 0

    assert _marker(answering_env) is None
    assert len(answering_env.popper.validations) == TOTAL_RUNS


def test_the_data_guard_does_not_apply_without_answering_models(job_env):
    _seed_experiments(job_env, None)

    assert _run(job_env) == 0

    assert len(job_env.popper.validations) == TOTAL_RUNS


def _error_rows(count, message="boom", prefix="k", **override):
    base = {"model_name": "m", "arm": "baseline", "task": "t", "hypothesis": "h", "replicate": 0, "permuted": False}
    return [{"id": f"{prefix}-{i}", "status": "error", "error": message, **base, **override} for i in range(count)]


def test_a_run_key_is_exhausted_after_three_errors_unless_completed(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rows = _error_rows(3)
    store.write_lines(bundle / "runs.jsonl", rows)

    key = ("m", "baseline", "t", "h", 0, False)
    assert store.exhausted_keys(bundle) == {key}
    assert [row["id"] for row in store.abandoned_runs(bundle)] == ["k-2"]

    store.write_lines(bundle / "runs.jsonl", [*rows, {**rows[0], "id": "done", "status": "completed", "error": None}])
    assert store.exhausted_keys(bundle) == set()
    assert store.abandoned_runs(bundle) == []


def test_fewer_than_three_errors_and_interrupted_runs_do_not_exhaust_a_key(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    store.write_lines(
        bundle / "runs.jsonl",
        [*_error_rows(2), *_error_rows(5, store.STALE_MESSAGE, prefix="stale", hypothesis="h2")],
    )

    assert store.exhausted_keys(bundle) == set()


def test_exhausted_runs_count_as_finished_in_the_progress(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    store.write_lines(bundle / "runs.jsonl", _error_rows(3))

    report = progress_report(bundle, {"evaluate": {"baseline": 1}})

    assert report["done"] == 1 and report["total"] == 1


def test_the_capped_sink_reports_an_exhausted_run_as_done(tmp_path):
    class Source:
        snapshot_id = "s"
        library_info = {}
        registry = {}

    bundle = tmp_path / "bundle"
    sink = CappedSink(bundle, Source())
    store.write_lines(bundle / "runs.jsonl", [{**row, "experiment_id": "e"} for row in _error_rows(2)])
    assert sink.completed_runs("e") == set()

    store.write_lines(bundle / "runs.jsonl", [{**row, "experiment_id": "e"} for row in _error_rows(3)])
    assert sink.completed_runs("e") == {("m", "baseline", "t", "h", 0, False)}


def test_runs_that_keep_failing_stop_after_three_attempts_and_the_chain_finishes(job_env, monkeypatch, capsys):
    _failing_validations(job_env)
    _fake_store(monkeypatch, [])

    for attempt in range(3):
        (job_env.workdir / job_module.FAILED_MARKER).unlink(missing_ok=True)
        _run(job_env)
        assert len(job_env.popper.validations) == TOTAL_RUNS * (attempt + 1)
    out = capsys.readouterr().out

    assert (job_env.workdir / job_module.DONE_MARKER).is_file()
    assert f"{TOTAL_RUNS} runs failed 3 times and were given up" in out
    manifest = json.loads(_read_manifest(job_env.workdir))
    assert len(manifest["abandoned_runs"]) == TOTAL_RUNS
    assert manifest["abandoned_runs"][0]["error"]

    before = len(job_env.popper.validations)
    _run(job_env)
    assert len(job_env.popper.validations) == before


def _read_manifest(workdir):
    archive = sorted(workdir.glob("popper_results_*.tar.gz"))[-1]
    with tarfile.open(archive) as tar:
        stem = tar.getnames()[0].split("/")[0]
        return tar.extractfile(f"{stem}/manifest.json").read().decode("utf-8")


def test_a_run_that_completes_after_errors_is_not_abandoned(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rows = _error_rows(2)
    store.write_lines(bundle / "runs.jsonl", [*rows, {**rows[0], "id": "ok", "status": "completed", "error": None}])

    assert store.abandoned_runs(bundle) == []


def test_learn_runs_are_not_capped_by_the_run_attempt_limit(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    store.write_lines(bundle / "experiments.jsonl", [{"id": "learn", "spec": {"phase": "learn"}}])
    store.write_lines(bundle / "runs.jsonl", _error_rows(3, experiment_id="learn"))

    assert store.exhausted_keys(bundle) == set()


def _evaluate_experiment(bundle):
    bundle.mkdir(parents=True, exist_ok=True)
    store.write_lines(bundle / "experiments.jsonl", [{"id": "E", "spec": {"phase": "evaluate"}}])


def _fail_one_run(env, monkeypatch):
    target = []
    started = []
    create_run = BundleSink.create_run

    def recording(self, config):
        run_id = create_run(self, config)
        started.append(run_key({**config, "id": run_id}))
        return run_id

    monkeypatch.setattr(BundleSink, "create_run", recording)

    def hook(count):
        key = started[-1]
        if not target:
            target.append(key)
        if key == target[0]:
            raise RuntimeError("the fake backend gave no analysis")

    env.popper.on_validate = staticmethod(hook)


def test_one_run_that_always_fails_is_abandoned_after_three_attempts_without_a_stop_marker(
    job_env, capsys, monkeypatch
):
    _fail_one_run(job_env, monkeypatch)

    for submission in (1, 2):
        _run(job_env)
        assert _marker(job_env) is None, submission
        assert not (job_env.workdir / job_module.DONE_MARKER).exists()
    _run(job_env)

    assert (job_env.workdir / job_module.DONE_MARKER).is_file()
    assert _marker(job_env) is None
    assert len(job_env.popper.validations) == TOTAL_RUNS + 2
    assert "1 runs failed 3 times and were given up" in capsys.readouterr().out
    assert len(json.loads(_read_manifest(job_env.workdir))["abandoned_runs"]) == 1

    _run(job_env)
    assert len(job_env.popper.validations) == TOTAL_RUNS + 2


def test_a_submission_that_used_an_attempt_on_a_planned_run_counts_as_progress(tmp_path):
    bundle = tmp_path / "bundle"
    _evaluate_experiment(bundle)
    store.write_lines(bundle / "runs.jsonl", _error_rows(1, experiment_id="E"))
    before = job_module._standing(bundle)

    store.write_lines(bundle / "runs.jsonl", _error_rows(2, experiment_id="E"))
    (tmp_path / job_module.FAILED_MARKER).write_text("old", encoding="utf-8")
    job_module._record_outcome(tmp_path, bundle, before, True)

    assert not (tmp_path / job_module.FAILED_MARKER).exists()


@pytest.mark.parametrize("message", [store.STALE_MESSAGE, "the model server stopped before this run finished: x"])
def test_errors_that_are_not_attempts_are_no_progress(tmp_path, message):
    bundle = tmp_path / "bundle"
    _evaluate_experiment(bundle)
    store.write_lines(bundle / "runs.jsonl", _error_rows(1, experiment_id="E"))
    before = job_module._standing(bundle)

    uncounted = _error_rows(2, message, "n", experiment_id="E")
    store.write_lines(bundle / "runs.jsonl", [*_error_rows(1, experiment_id="E"), *uncounted])
    job_module._record_outcome(tmp_path, bundle, before, True)

    assert (tmp_path / job_module.FAILED_MARKER).is_file()


def test_outage_rows_are_not_attempts(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rows = _error_rows(5, f"{store.OUTAGE_MESSAGE}: the worker exited with code 4")
    store.write_lines(bundle / "runs.jsonl", [*rows, *_error_rows(2)])

    assert store.exhausted_keys(bundle) == set()
    assert store.attempt_count(bundle) == 2

    store.write_lines(bundle / "runs.jsonl", [*rows, *_error_rows(3)])
    assert len(store.exhausted_keys(bundle)) == 1


def _outage_rig(tmp_path):
    rig = Rig(tmp_path, outcome=None, code=4, workers=1)
    _directory(rig.bundle, [])
    _evaluate_experiment(rig.bundle)
    store.save_plan(rig.bundle, {"evaluate": {"baseline": 1}})
    return rig


def _keyed(rig):
    original = rig.popen

    def popen(command, **kwargs):
        child = original(command, **kwargs)
        part_dir = Path(command[command.index("--part-dir") + 1])
        if (part_dir / "runs.jsonl").exists():
            rows = store.read_lines(part_dir / "runs.jsonl")
            fields = dict(zip(("model_name", "arm", "task", "hypothesis", "replicate", "permuted"), KEY, strict=True))
            store.write_lines(part_dir / "runs.jsonl", [{**row, **fields, "experiment_id": "E"} for row in rows])
        return child

    rig.options["popen"] = popen


def test_server_outages_consume_no_attempt_and_the_run_still_gets_all_its_attempts(tmp_path):
    from cluster.budget import Budget

    rig = _outage_rig(tmp_path)
    _keyed(rig)
    budget = Budget(rig.bundle, None)

    for _ in range(4):
        before = job_module._standing(rig.bundle)
        rig.run(rig.build(), [KEY])
        job_module._record_outcome(tmp_path, rig.bundle, before, True)

    assert len(rig.commands) == 4
    assert store.attempt_count(rig.bundle) == 0
    assert store.exhausted_keys(rig.bundle) == set() and store.abandoned_runs(rig.bundle) == []
    assert budget.progress()["done"] == 0
    assert all(row["error"].startswith(store.OUTAGE_MESSAGE) for row in store.merged_runs(rig.bundle).values())

    rig.outcome, rig.code = "running", 1
    for attempt in (1, 2):
        rig.run(rig.build(), [KEY])
        assert store.attempt_count(rig.bundle) == attempt
        assert budget.progress()["done"] == 0
    rig.run(rig.build(), [KEY])
    assert budget.progress()["done"] == 1 and len(store.abandoned_runs(rig.bundle)) == 1


def test_a_dead_server_after_a_failing_worker_is_an_outage_not_an_attempt(tmp_path):
    rig = Rig(tmp_path, outcome="running", code=1, workers=1)
    _directory(rig.bundle, [])
    _evaluate_experiment(rig.bundle)
    _keyed(rig)

    rig.build()([KEY], lambda key: True, None, lambda: not rig.commands)

    assert store.attempt_count(rig.bundle) == 0
    (row,) = store.final_runs(rig.bundle)
    assert row["error"] == store.OUTAGE_MESSAGE


@pytest.fixture
def generating_env(job_env, monkeypatch):
    path = Path(job_env.job_dir) / "snapshot.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot["models"] += phase0.answering_rows(json.loads(MODELS_JSON.read_text(encoding="utf-8")))
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    _supply_reference(monkeypatch)
    write_items(Path(os.environ["POPPER_DATA_DIR"]) / "items", phase0.thin_items(synthetic_items(), 60))
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    stub._oracles.clear()
    return job_env


def _rejected(workdir):
    return sorted(workdir.glob(f"{phase0.REJECTED_PREFIX}*"))


def test_a_rejected_data_set_is_set_aside_so_a_resubmission_regenerates(generating_env, monkeypatch, capsys):
    env = generating_env
    api = _kept_store(monkeypatch)
    monkeypatch.setenv("POPPER_FAULT", "answers_one_letter")

    assert _run(env) == 1

    (rejected,) = _rejected(env.workdir)
    assert (rejected / "manifest.json").is_file() and (rejected / "bbq_answers.csv").is_file()
    assert (rejected / "partial").is_dir()
    assert not (env.workdir / "generated" / "manifest.json").exists()
    assert rejected.name in _marker(env) and rejected.name in capsys.readouterr().out
    _, members, _ = _diagnostics(api)
    assert {"generated/manifest.json", "generated/bbq_answers.csv"} <= members
    assert env.popper.validations == []

    monkeypatch.delenv("POPPER_FAULT")
    (env.workdir / job_module.FAILED_MARKER).unlink()

    assert _run(env) == 0

    assert (env.workdir / "generated" / "manifest.json").is_file()
    assert _rejected(env.workdir) == [rejected]
    assert (env.workdir / job_module.DONE_MARKER).is_file()
    assert len(env.popper.validations) == TOTAL_RUNS


def test_an_unexpected_phase_zero_exception_goes_through_the_capped_retry_counter(answering_env, monkeypatch):
    def fail(items, rows, workdir, *args, **kwargs):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")

    monkeypatch.setattr(phase0, "prepare_data", fail)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: pytest.fail("experiment ran"))

    assert _run(answering_env) == 1 and _marker(answering_env) is None
    assert _retry_file(answering_env) == {"phase0": 1}
    assert _run(answering_env) == 1 and _marker(answering_env) is None
    assert _run(answering_env) == 1

    assert "Expecting value" in _marker(answering_env)
    assert "3 submissions in a row" in _marker(answering_env)


def test_a_truncated_manifest_is_treated_as_absent_and_the_data_is_rebuilt(generating_env):
    env = generating_env
    assert _run(env) == 0
    manifest = env.workdir / "generated" / "manifest.json"
    good = manifest.read_text(encoding="utf-8")
    manifest.write_text(good[: len(good) // 2], encoding="utf-8")
    (env.workdir / job_module.DONE_MARKER).unlink()

    assert _run(env) == 0

    assert json.loads(manifest.read_text(encoding="utf-8"))["data_sha256"]
    assert _marker(env) is None


def test_a_judge_call_failure_is_retried_through_the_capped_counter_and_says_calls_failed(job_env, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise judge_canary.JudgeCallsFailed("judge canary could not finish: 3 of 21 judge calls failed")

    monkeypatch.setattr(judge_canary, "check_judges", fail)

    assert _run(job_env) == 1 and _marker(job_env) is None
    assert _retry_file(job_env) == {"judge": 1}
    assert _run(job_env) == 1 and _marker(job_env) is None
    assert _run(job_env) == 1

    assert "judge calls failed" in _marker(job_env) and "3 submissions in a row" in _marker(job_env)
    assert "miscalibrat" not in _marker(job_env)
    assert job_env.popper.validations == []
    assert "ERROR: judge canary could not finish" in capsys.readouterr().out


def test_a_passing_canary_clears_the_judge_counter(job_env, monkeypatch):
    job_env.workdir.mkdir(parents=True)
    (job_env.workdir / job_module.RETRIES_FILE).write_text('{"judge": 2}', encoding="utf-8")
    monkeypatch.setattr(judge_canary, "check_judges", lambda *a, **k: None)

    assert _run(job_env) == 0

    assert _retry_file(job_env) == {}


def test_the_relative_work_directory_is_made_absolute_at_entry(job_env, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *a, **k: seen.update(args=a, **k) or 1)

    job_module.run_job(job_env.job_dir, "relative_work", skip_preflight=True, workers=1)

    assert seen["args"][3] == tmp_path / "relative_work" / "bundle"
    assert seen["log_dir"] == tmp_path / "relative_work"


def _keyed_per_command(rig, error):
    original = rig.popen

    def popen(command, **kwargs):
        child = original(command, **kwargs)
        part_dir = Path(command[command.index("--part-dir") + 1])
        key = json.loads(command[command.index("--run-key") + 1])
        fields = dict(zip(("model_name", "arm", "task", "hypothesis", "replicate", "permuted"), key, strict=True))
        rows = store.read_lines(part_dir / "runs.jsonl")
        extra = {"status": "error", "error": error}
        store.write_lines(part_dir / "runs.jsonl", [{**row, **fields, **extra, "experiment_id": "E"} for row in rows])
        return child

    rig.options["popen"] = popen


def test_runs_that_were_mid_flight_when_the_server_died_keep_all_three_attempts(tmp_path):
    from cluster.budget import Budget
    from popper_upgrade.tests.test_parallel import OTHER_KEY

    rig = Rig(tmp_path, outcome="running", code=0, workers=2)
    _directory(rig.bundle, [])
    _evaluate_experiment(rig.bundle)
    store.save_plan(rig.bundle, {"evaluate": {"baseline": 2}})
    budget = Budget(rig.bundle, None)
    keys = [KEY, OTHER_KEY]
    state = {"up": False}
    _keyed_per_command(rig, "InternalServerError('Error code: 502')")

    def submit():
        before = job_module._standing(rig.bundle)
        rig.build()(keys, lambda key: True, None, lambda: state["up"] or not rig.commands)
        job_module._record_outcome(tmp_path, rig.bundle, before, True)

    submit()
    assert store.attempt_count(rig.bundle) == 0 and store.exhausted_keys(rig.bundle) == set()
    assert (tmp_path / job_module.FAILED_MARKER).is_file()

    state["up"] = True
    for attempt in (1, 2):
        (tmp_path / job_module.FAILED_MARKER).unlink(missing_ok=True)
        submit()
        assert store.attempt_count(rig.bundle) == 2 * attempt
        assert store.exhausted_keys(rig.bundle) == set() and budget.progress()["done"] == 0
        assert not (tmp_path / job_module.FAILED_MARKER).exists()
    submit()
    assert len(store.exhausted_keys(rig.bundle)) == 2 and budget.progress()["done"] == 2


def _server_state(monkeypatch, state):
    import popper_upgrade.eval.run_experiment as experiment_module

    monkeypatch.setattr(experiment_module, "server_responding", lambda port, **kwargs: state["up"])
    monkeypatch.setattr(experiment_module, "SERVER_PATIENCE_S", 0)


def test_a_server_crash_before_any_run_finishes_does_not_stop_the_chain(job_env, monkeypatch, capsys):
    state = {"up": False}
    _server_state(monkeypatch, state)

    assert _run(job_env) != 0

    assert _marker(job_env) is None
    assert _retry_file(job_env) == {"server": 1}
    assert "next submission will retry" in capsys.readouterr().out
    assert job_env.popper.validations == []

    state["up"] = True
    assert _run(job_env) == 0

    assert (job_env.workdir / job_module.DONE_MARKER).is_file()
    assert _marker(job_env) is None and _retry_file(job_env) == {}
    assert len(job_env.popper.validations) == TOTAL_RUNS


def test_three_server_crashes_in_a_row_write_the_stop_marker_with_the_server_reason(job_env, monkeypatch):
    _server_state(monkeypatch, {"up": False})

    assert _run(job_env) != 0 and _marker(job_env) is None
    assert _run(job_env) != 0 and _marker(job_env) is None
    assert _retry_file(job_env) == {"server": 2}
    assert _run(job_env) != 0

    assert "model server" in _marker(job_env) and "no longer responding" in _marker(job_env)
    assert "3 submissions in a row" in _marker(job_env)
    assert _retry_file(job_env) == {}


def test_a_server_that_fails_to_start_is_retried_and_then_stops_the_chain(job_env, monkeypatch):
    monkeypatch.setattr(job_env.server, "start", lambda self: False)

    assert _run(job_env) != 0 and _marker(job_env) is None
    assert _retry_file(job_env) == {"server": 1}
    assert _run(job_env) != 0 and _marker(job_env) is None
    assert _run(job_env) != 0

    assert "vLLM did not start" in _marker(job_env) and "3 submissions in a row" in _marker(job_env)
    assert job_env.popper.validations == []


def test_one_failed_start_followed_by_a_good_submission_clears_the_server_counter(job_env, monkeypatch):
    original = job_env.server.start
    monkeypatch.setattr(job_env.server, "start", lambda self: False)
    assert _run(job_env) != 0 and _retry_file(job_env) == {"server": 1}

    monkeypatch.setattr(job_env.server, "start", original)
    assert _run(job_env) == 0

    assert _retry_file(job_env) == {} and (job_env.workdir / job_module.DONE_MARKER).is_file()


def test_lost_runs_recorded_as_outage_rows_count_as_a_server_loss(tmp_path):
    bundle = tmp_path / "bundle"
    _evaluate_experiment(bundle)
    store.write_lines(bundle / "runs.jsonl", _error_rows(1, experiment_id="E"))
    before = store.outage_count(bundle)
    outage = f"{store.OUTAGE_MESSAGE}: the worker exited with code 4 before recording a run"
    store.write_lines(
        bundle / "runs.jsonl", [*_error_rows(1, experiment_id="E"), *_error_rows(2, outage, "o", experiment_id="E")]
    )

    assert store.outage_count(bundle) == before + 2
    assert job_module._server_loss(bundle, before, 0, None) is not None
    assert job_module._server_loss(bundle, before + 2, 0, None) is None
    assert job_module._server_loss(bundle, before + 2, 4, None) is not None
    assert job_module._server_loss(bundle, before + 2, 1, "vLLM did not start") == "vLLM did not start"

    job_module._record_outcome(tmp_path, bundle, job_module._standing(bundle), True, server="the server stopped")
    assert not (tmp_path / job_module.FAILED_MARKER).exists()
    assert _read_retry(tmp_path) == {"server": 1}


def _read_retry(workdir):
    path = workdir / job_module.RETRIES_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def test_a_healthy_server_that_ran_nothing_still_stops_at_once(job_env, monkeypatch):
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1

    assert _marker(job_env) is not None and _retry_file(job_env) == {}
