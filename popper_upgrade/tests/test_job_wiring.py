import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from cluster import common, fetch, hfstore, phase0, preflight, store, worker
from cluster.budget import Budget
from popper_upgrade.answers import stub
from popper_upgrade.db.bundle import BundleSink
from popper_upgrade.serving.fake import FakeVllmServer
from popper_upgrade.tests.fakes import FakeEmbedder, write_job
from popper_upgrade.tests.test_hfstore import FakeApi
from popper_upgrade.tests.test_job_preflight import Usage
from popper_upgrade.tests.test_nightly import Clock, _bundle, _timed, _write


def _arm_run(run_id, arm, seconds):
    return {**_timed(run_id, "eval", seconds), "arm": arm}


def _arm_bundle(tmp_path, runs):
    bundle = _bundle(tmp_path)
    _write(bundle, "experiments.jsonl", [{"id": "eval", "spec": {"phase": "evaluate"}}])
    store.write_lines(bundle / "runs.jsonl", runs)
    return bundle


def test_the_estimate_is_the_arm_median_then_the_global_median_then_the_hint(tmp_path):
    bundle = _arm_bundle(
        tmp_path,
        [
            _arm_run("a", "baseline", 100),
            _arm_run("b", "baseline", 300),
            _arm_run("c", "skills", 1000),
            _arm_run("d", "skills", 3000),
            _arm_run("e", "skills", 2000),
        ],
    )
    budget = Budget(bundle, 7, Clock())
    budget.hint = 42

    assert budget.estimate("evaluate", "baseline") == 200
    assert budget.estimate("evaluate", "skills") == 2000
    assert budget.estimate("evaluate", "skills_reviewer") == 1000
    assert budget.estimate("evaluate") == 1000
    assert budget.estimate("learn", "skills") == 42


def test_may_start_uses_the_arm_estimate(tmp_path):
    bundle = _arm_bundle(tmp_path, [_arm_run("a", "baseline", 60), _arm_run("c", "skills", 3100)])
    clock = Clock()
    budget = Budget(bundle, 1.0, clock)

    assert budget.may_start("evaluate", "baseline") is True
    assert budget.may_start("evaluate", "skills") is False
    assert budget.exhausted is True


def test_can_spend_keeps_the_ten_minute_safety(tmp_path):
    clock = Clock()
    budget = Budget(tmp_path / "bundle", 1.0, clock)

    assert budget.can_spend(3000) is True
    assert budget.can_spend(3001) is False
    clock.advance(10)
    assert budget.can_spend(2991) is False
    assert Budget(tmp_path / "bundle", None, Clock()).can_spend(10**9) is True


def _answering(name, disk):
    return {
        "name": name,
        "backend": "vllm",
        "served_model_id": f"Qwen/{name}",
        "revision": "r" * 40,
        "min_disk_gb": disk,
        "serving": {"role": "answering", "params_b": 1.0},
    }


def _disk_job(tmp_path, monkeypatch, free_gb, answering=(), cached=False):
    job = write_job(tmp_path / "job", min_disk_gb=60, revision="1" * 40)
    path = Path(job["dir"]) / "snapshot.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot["models"] += list(answering)
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda p: Usage(10**12, 0, free_gb * preflight.GB))
    monkeypatch.setattr(preflight.fetch, "weights_cached", lambda *args, **kwargs: cached)
    return job


def test_the_disk_check_adds_the_largest_answering_model_to_the_agent_model(tmp_path, monkeypatch):
    answering = [_answering("small", 8), _answering("large", 60), _answering("mid", 25)]

    enough = _disk_job(tmp_path, monkeypatch, 125, answering)
    assert preflight.check_disk(enough)["ok"] is True
    assert "120 GB needed" in preflight.check_disk(enough)["detail"]

    short = _disk_job(tmp_path / "b", monkeypatch, 100, answering)
    detail = preflight.check_disk(short)
    assert detail["ok"] is False
    assert "120 GB" in detail["detail"] and "60 GB for the largest answering model" in detail["detail"]


def test_a_cached_agent_still_needs_room_for_the_largest_answering_model(tmp_path, monkeypatch):
    answering = [_answering("large", 60)]

    assert preflight.check_disk(_disk_job(tmp_path, monkeypatch, 50, answering, cached=True))["ok"] is False
    ok = preflight.check_disk(_disk_job(tmp_path / "b", monkeypatch, 70, answering, cached=True))
    assert ok["ok"] is True and "already there" in ok["detail"]


def test_a_finished_generation_no_longer_counts(tmp_path, monkeypatch):
    job = _disk_job(tmp_path, monkeypatch, 70, [_answering("large", 60)])
    monkeypatch.setattr(phase0, "data_ready", lambda *args: True)
    monkeypatch.setattr(preflight, "load_items", lambda path: {})

    assert preflight.check_disk(job, tmp_path / "work")["ok"] is True
    assert preflight.check_disk(job)["ok"] is False


def test_the_preflight_passes_the_workdir_to_the_disk_check(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        preflight, "check_disk", lambda *args: seen.append(args) or {"name": "disk", "ok": True, "detail": ""}
    )
    monkeypatch.setattr(preflight, "CHECKS", (("disk", "check_disk"),))

    preflight.run_preflight({"dir": "x"}, tmp_path)

    assert seen == [({"dir": "x"}, tmp_path)]


def test_delete_model_removes_only_that_models_cache_directory(tmp_path):
    hub = tmp_path / "hub"
    (hub / "models--Qwen--A" / "snapshots" / "r").mkdir(parents=True)
    (hub / "models--Qwen--A" / "snapshots" / "r" / "w.safetensors").write_bytes(b"w")
    (hub / "models--Qwen--B").mkdir(parents=True)

    assert fetch.delete_model("Qwen/A", home=tmp_path) is True
    assert fetch.delete_model("Qwen/A", home=tmp_path) is False
    assert not (hub / "models--Qwen--A").exists() and (hub / "models--Qwen--B").exists()


def _data_archive(path):
    path.write_bytes(b"x")
    return path


def test_data_archives_upload_under_the_namespace_and_stay_in_the_backlog(tmp_path):
    api = FakeApi()
    store_ = hfstore.HfStore(tmp_path, "ns", token="t", api=api, sleep=lambda s: None)
    archive = _data_archive(tmp_path / "popper_data_abc.tar.gz")
    parts = tmp_path / "bundle" / "parts"
    parts.mkdir(parents=True)

    store_.enqueue("data", archive.name.removesuffix(".tar.gz"), archive)
    store_.enqueue_backlog(parts)

    assert store_.flush(timeout=5) is True
    assert api.uploaded == ["ns/data/popper_data_abc.tar.gz"]


def test_pull_data_lists_only_this_namespaces_data_archives(tmp_path):
    api = FakeApi(
        remote=[
            "ns/data/popper_data_a.tar.gz",
            "ns/data/popper_data_b.tar.gz",
            "other/data/x.tar.gz",
            "ns/learn.tar.gz",
        ]
    )
    store_ = hfstore.HfStore(tmp_path, "ns", token="t", api=api)

    pulled = store_.pull_data(tmp_path / "dl")

    assert [path.name for path in pulled] == ["popper_data_a.tar.gz", "popper_data_b.tar.gz"]
    assert hfstore.HfStore(tmp_path, "ns", api=api).pull_data(tmp_path / "x") == []
    assert hfstore.HfStore(tmp_path, "ns", token="t", api=FakeApi(unreachable=True)).pull_data(tmp_path / "y") == []


def test_the_stub_answers_deterministically_with_the_correct_letter_most_of_the_time(tmp_path, monkeypatch):
    from popper_upgrade.answers.items import TABLES
    from popper_upgrade.answers.prompts import build_question
    from popper_upgrade.tests.data_fixtures import synthetic_items, write_items

    items = synthetic_items()
    write_items(tmp_path / "items", items)
    stub._oracles.clear()
    questions = [build_question("bbq", item) for item in items["bbq"]]

    first = [stub.stub_choice("m", q["prompt"], q["letters"], tmp_path / "items") for q in questions]
    second = [stub.stub_choice("m", q["prompt"], q["letters"], tmp_path / "items") for q in questions]
    other = [stub.stub_choice("n", q["prompt"], q["letters"], tmp_path / "items") for q in questions]

    assert first == second and first != other
    accuracy = sum(choice == q["correct"] for choice, q in zip(first, questions, strict=True)) / len(questions)
    assert 0.85 <= accuracy <= 0.99
    assert set(first) <= set("ABC") and len(TABLES) == 3


def test_the_fake_server_answers_a_guided_choice_with_one_of_its_letters():
    import urllib.request

    server = FakeVllmServer("fake", 0, host="127.0.0.1")
    assert server.start() is True
    try:
        port = server._fake.server_address[1]
        body = json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "q"}], "structured_outputs": {"choice": ["A", "B"]}}
        ).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
    finally:
        server.stop()

    assert content in ("A", "B")


def test_worker_shares_curation_decisions_through_the_bundle_directory(tmp_path, monkeypatch):
    seen = {}
    real = BundleSink

    class Sink(real):
        def __init__(self, directory, snapshot, **kwargs):
            seen["peers"] = kwargs.get("peers")
            super().__init__(directory, snapshot, **kwargs)

    from popper_upgrade.tests.test_run_experiment import _snapshot, _write_spec

    _snapshot(tmp_path)
    bundle = tmp_path / "bundle"
    part = bundle / "parts" / "p1"
    monkeypatch.setattr(worker, "BundleSink", Sink)
    monkeypatch.setattr(worker.common, "_load_config", lambda: SimpleNamespace(DATA_DIR=tmp_path))
    monkeypatch.setattr(worker, "Embedder", FakeEmbedder)
    monkeypatch.setattr(worker, "server_responding", lambda port: False)
    monkeypatch.setattr("popper_upgrade.eval.run_experiment.SERVER_PATIENCE_S", 0)
    args = SimpleNamespace(
        part_dir=str(part),
        library=str(tmp_path / "snap.json"),
        model="llama3.1:8b",
        upstream_port=1,
        spec=str(_write_spec(tmp_path)),
    )

    assert worker._execute(args) == worker.EXIT_SERVER_EXITED

    assert seen["peers"] == [bundle]


def test_worker_reads_the_tables_from_the_data_dir_argument(tmp_path, monkeypatch):
    parsed = worker.parse_args(
        [
            "--spec",
            "s",
            "--model",
            "m",
            "--library",
            "l",
            "--part-dir",
            "p",
            "--run-key",
            "[]",
            "--upstream-port",
            "1",
            "--environment",
            "cluster",
            "--log",
            "x",
            "--data-dir",
            "/generated",
        ]
    )

    assert parsed.data_dir == "/generated"
    assert (
        worker.parse_args(
            [
                "--spec",
                "s",
                "--model",
                "m",
                "--library",
                "l",
                "--part-dir",
                "p",
                "--run-key",
                "[]",
                "--upstream-port",
                "1",
                "--environment",
                "cluster",
                "--log",
                "x",
            ]
        ).data_dir
        is None
    )


def test_parallel_workers_are_started_with_the_data_dir(tmp_path):
    from cluster import parallel

    captured = {}

    class Dispatcher:
        def __init__(self, workers, command_for, on_finished, **kwargs):
            captured["command"] = command_for(("m", "a", "t", "h", 0, False), tmp_path / "part", tmp_path / "log")

        def run(self, *args):
            return None

    original = parallel.Dispatcher
    parallel.Dispatcher = Dispatcher
    try:
        run = parallel.build_parallel(
            {"dir": str(tmp_path), "spec": "spec.json"},
            tmp_path / "bundle",
            tmp_path,
            2,
            None,
            tmp_path / "lib.json",
            {"name": "m"},
            9999,
            data_dir=tmp_path / "generated",
        )
        run([], lambda key: True, None, lambda: True)
    finally:
        parallel.Dispatcher = original

    command = captured["command"]
    assert command[command.index("--data-dir") + 1] == str((tmp_path / "generated").resolve())


@pytest.mark.parametrize(
    ("error", "stops"),
    [
        (common.PermanentStop("canary failed"), True),
        (ValueError("plain"), False),
    ],
)
def test_permanent_stops_call_on_stop_with_their_reason(monkeypatch, tmp_path, error, stops):
    reasons = []
    monkeypatch.setattr(common, "_load_config", lambda: SimpleNamespace())
    monkeypatch.setattr(common, "Embedder", FakeEmbedder)
    monkeypatch.setattr(common, "SnapshotSkillSource", lambda path, embedder: SimpleNamespace())
    monkeypatch.setattr(common, "open_library", lambda *args: SimpleNamespace())
    monkeypatch.setattr(common, "bundle_learning", lambda *args: None)
    monkeypatch.setattr(common, "CappedSink", lambda *args, **kwargs: None)

    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(common, "run_experiment", failing)

    code = common.run_experiment_job(
        tmp_path / "spec.json", "m", tmp_path / "s.json", tmp_path / "b", on_stop=reasons.append
    )

    assert code == 1
    assert reasons == (["canary failed"] if stops else [])


def test_learning_failed_calls_on_stop(monkeypatch, tmp_path):
    reasons = []
    monkeypatch.setattr(common, "_load_config", lambda: SimpleNamespace())
    monkeypatch.setattr(common, "Embedder", FakeEmbedder)
    monkeypatch.setattr(common, "SnapshotSkillSource", lambda path, embedder: SimpleNamespace())
    monkeypatch.setattr(common, "open_library", lambda *args: SimpleNamespace())
    monkeypatch.setattr(common, "bundle_learning", lambda *args: None)
    monkeypatch.setattr(common, "CappedSink", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        common, "run_experiment", lambda *a, **k: (_ for _ in ()).throw(common.LearningFailed("no skills"))
    )

    assert (
        common.run_experiment_job(
            tmp_path / "spec.json", "m", tmp_path / "s.json", tmp_path / "b", on_stop=reasons.append
        )
        == 1
    )
    assert reasons == ["no skills"]


def test_the_experiment_reads_the_tables_from_the_given_generated_directory(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(common, "_load_config", lambda: SimpleNamespace(DATA_DIR="/repo/data"))
    monkeypatch.setattr(common, "Embedder", FakeEmbedder)
    monkeypatch.setattr(common, "SnapshotSkillSource", lambda path, embedder: SimpleNamespace())
    monkeypatch.setattr(common, "open_library", lambda *args: SimpleNamespace())
    monkeypatch.setattr(common, "bundle_learning", lambda *args: None)
    monkeypatch.setattr(common, "CappedSink", lambda *args, **kwargs: None)
    monkeypatch.setattr(common, "run_experiment", lambda *a, **k: seen.update(k))

    common.run_experiment_job(
        tmp_path / "spec.json", "m", tmp_path / "s.json", tmp_path / "b", data_dir=tmp_path / "generated"
    )
    assert seen["data_dir"] == str(tmp_path / "generated")

    monkeypatch.setenv("POPPER_DATA_DIR", str(tmp_path / "root"))
    common.run_experiment_job(tmp_path / "spec.json", "m", tmp_path / "s.json", tmp_path / "b")
    assert seen["data_dir"] == str(tmp_path / "root" / "generated")


def test_the_generated_archive_holds_exactly_the_data_files(tmp_path):
    out = tmp_path / "generated"
    out.mkdir()
    for name in phase0.DATA_FILES:
        (out / name).write_text("x", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"data_sha256": "abc"}), encoding="utf-8")

    archive = phase0.pack_data(out, tmp_path)

    assert archive.name == "popper_data_abc.tar.gz"
    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == sorted(phase0.DATA_FILES)
    (out / "manifest.json").write_text(json.dumps({"data_sha256": "def"}), encoding="utf-8")
    assert phase0.pack_data(out, tmp_path).name == "popper_data_def.tar.gz"
    assert not archive.exists()


def test_the_one_letter_fault_makes_the_stub_degenerate(monkeypatch):
    monkeypatch.setenv("POPPER_FAULT", "answers_one_letter")

    assert {stub.stub_choice("m", f"prompt {i}", ["A", "B", "C"]) for i in range(30)} == {"A"}
