import contextlib
import json
from types import SimpleNamespace

import pytest

import popper_upgrade.eval.run_experiment as run_module
from cluster import worker
from popper_upgrade import models
from popper_upgrade.eval.spec import run_identity
from popper_upgrade.serving.usage import UsageCounter
from popper_upgrade.tests.fakes import VLLM_MODEL, FakeEmbedder, FakeSink, FakeUpstream, post_chat
from popper_upgrade.tests.test_run_experiment import _reference, _snapshot, _write_spec

KEY = ("llama3.1:8b", "baseline", "gender_bias", "gender hypothesis one", 0, False)


class RecordingSession:
    instances = []

    def __init__(self, spec, source, sink, curator, reviewer, extractor, trajectory_dir, **kwargs):
        self.spec = spec
        self.sink = sink
        self.trajectory_dir = trajectory_dir
        type(self).instances.append(self)

    def run(self):
        self.sink.create_run({"hypothesis": self.spec.hypothesis, "experiment_id": self.spec.experiment_id})
        return "run"


@pytest.fixture
def sessions(monkeypatch):
    cls = type("Session", (RecordingSession,), {"instances": []})
    monkeypatch.setattr(run_module, "RunSession", cls)
    monkeypatch.setattr(
        run_module, "build_agents", lambda kwargs, skills, reviewer, extractor, guided=False: (None, None, None)
    )
    return cls.instances


def _single(tmp_path, key=KEY, **kwargs):
    counter = UsageCounter()
    return run_module.run_single(
        _write_spec(tmp_path),
        "llama3.1:8b",
        _snapshot(tmp_path),
        FakeSink(),
        "laptop",
        key,
        counter,
        1234,
        data_dir=tmp_path,
        trajectory_dir=tmp_path / "traj",
        **kwargs,
    )


def test_run_single_runs_exactly_the_requested_key(tmp_path, sessions):
    experiment_id = _single(tmp_path, key=list(KEY))

    assert [run_identity(session.spec) for session in sessions] == [KEY]
    assert sessions[0].spec.popper_kwargs["server_port"] == 1234
    assert sessions[0].spec.experiment_id == experiment_id


def test_run_single_rejects_unknown_key(tmp_path, sessions):
    with pytest.raises(ValueError, match="run key not found"):
        _single(tmp_path, key=("llama3.1:8b", "baseline", "gender_bias", "gender hypothesis one", 99, False))

    assert sessions == []


def test_attach_serving_applies_rewriter_and_never_spawns(monkeypatch):
    monkeypatch.setattr(models.VllmServer, "start", lambda self: pytest.fail("spawned vLLM"))
    monkeypatch.setattr(models.ModelVllmServer, "start", lambda self: pytest.fail("spawned vLLM"))
    upstream = FakeUpstream(b"{}")
    model = {
        **VLLM_MODEL,
        "request_overrides": {"set": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}},
    }
    try:
        with models.attach_serving(model, upstream_port=upstream.port) as counter:
            assert counter.port not in (None, model["port"])
            post_chat(counter.port, {"model": "m", "messages": []})
        sent = json.loads(upstream.requests[0][1])
        assert sent["top_k"] == 20 and sent["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        upstream.close()


def test_attach_serving_defaults_to_the_stock_proxy_port(monkeypatch):
    captured = {}

    class Proxy:
        port = 777

        def __init__(self, listen_port, upstream_port, counter, **options):
            captured["args"] = (listen_port, upstream_port)

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(models, "UsageProxy", Proxy)
    with models.attach_serving(VLLM_MODEL) as counter:
        assert counter.port == 777
    assert captured["args"] == (0, VLLM_MODEL["port"] + 1)


def test_worker_environment_caps_threads_and_strips_upload_token():
    tokens = {"HF_UPLOAD_TOKEN": "t", "HF_TOKEN": "t", "HUGGING_FACE_HUB_TOKEN": "t"}
    env = worker.worker_environment({**tokens, "PATH": "p"})

    assert env["OMP_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "1"
    assert env["TOKENIZERS_PARALLELISM"] == "false" and env["PATH"] == "p"
    assert not {"HF_UPLOAD_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} & env.keys()


def test_worker_environment_is_offline():
    env = worker.worker_environment({"PATH": "p"})

    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"


@pytest.fixture
def worker_setup(tmp_path, monkeypatch, sessions):
    _snapshot(tmp_path)
    _reference(tmp_path / "data" / "generated")
    _reference(tmp_path / "generated")
    monkeypatch.setenv("POPPER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(worker.common, "_load_config", lambda: SimpleNamespace(DATA_DIR=tmp_path))
    monkeypatch.setattr(worker.common, "_export_serving_environment", lambda counter, model: None)
    monkeypatch.setattr(worker, "Embedder", FakeEmbedder)
    monkeypatch.setattr(worker, "server_responding", lambda port: True)
    attached = []

    @contextlib.contextmanager
    def attach(model, upstream_port=None):
        attached.append((model["name"], upstream_port))
        counter = UsageCounter()
        counter.port = 4321
        yield counter

    monkeypatch.setattr(worker, "attach_serving", attach)
    return attached


def _argv(tmp_path, **overrides):
    values = {
        "--spec": str(_write_spec(tmp_path)),
        "--model": "llama3.1:8b",
        "--library": str(tmp_path / "snap.json"),
        "--part-dir": str(tmp_path / "part"),
        "--run-key": json.dumps(KEY),
        "--upstream-port": "8002",
        "--environment": "laptop",
        "--log": str(tmp_path / "logs" / "worker.log"),
    }
    values.update(overrides)
    return [item for pair in values.items() for item in pair]


def test_worker_main_writes_only_its_part_dir(tmp_path, worker_setup, sessions):
    assert worker.main(_argv(tmp_path)) == 0

    assert (tmp_path / "part" / "runs.jsonl").exists() and (tmp_path / "part" / "trajectories").is_dir()
    assert not (tmp_path / "bundle").exists()
    assert worker_setup == [("llama3.1:8b", 8002)]
    assert [run_identity(session.spec) for session in sessions] == [KEY]
    assert sessions[0].spec.popper_kwargs["server_port"] == 4321
    assert sessions[0].trajectory_dir == tmp_path / "part" / "trajectories"


def test_worker_main_exits_4_when_the_upstream_is_unreachable(tmp_path, worker_setup, sessions, monkeypatch):
    monkeypatch.setattr(worker, "server_responding", lambda port: False)
    monkeypatch.setattr("popper_upgrade.eval.run_experiment.SERVER_PATIENCE_S", 0)

    assert worker.main(_argv(tmp_path)) == 4
    assert sessions == [] and worker_setup == []


def test_worker_main_exits_1_for_an_unknown_key(tmp_path, worker_setup, sessions):
    bad = json.dumps(["llama3.1:8b", "baseline", "gender_bias", "gender hypothesis one", 99, False])

    assert worker.main(_argv(tmp_path, **{"--run-key": bad})) == 1
    assert "run key not found" in (tmp_path / "logs" / "worker.log").read_text(encoding="utf-8")
    assert sessions == []


def test_exit1_fault_fires_once_and_only_with_the_fake_backend(tmp_path, capsys):
    parts = tmp_path / "parts"
    parts.mkdir()
    args = SimpleNamespace(part_dir=str(parts / "a"))
    armed = {"POPPER_FAKE_BACKEND": "1", "POPPER_FAULT": "worker_exit1"}

    assert worker.injected_fault(args, {"POPPER_FAULT": "worker_exit1"}) is None
    assert worker.injected_fault(args, {"POPPER_FAKE_BACKEND": "1"}) is None
    assert worker.injected_fault(args, {**armed, "POPPER_FAULT": "other"}) is None
    assert worker.injected_fault(args, armed) == 1
    assert "fault injected: worker_exit1" in capsys.readouterr().err
    assert worker.injected_fault(SimpleNamespace(part_dir=str(parts / "b")), armed) is None


def test_worker_paths_are_absolute_before_the_agent_can_change_directory(tmp_path, worker_setup, sessions, monkeypatch):
    monkeypatch.chdir(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    original = worker.attach_serving

    @contextlib.contextmanager
    def moving(model, upstream_port=None):
        with original(model, upstream_port) as counter:
            monkeypatch.chdir(elsewhere)
            yield counter

    monkeypatch.setattr(worker, "attach_serving", moving)
    argv = _argv(
        tmp_path,
        **{
            "--spec": "spec.json",
            "--library": "snap.json",
            "--part-dir": "part",
            "--log": "logs/worker.log",
            "--data-dir": "generated",
        },
    )
    _write_spec(tmp_path)

    assert worker.main(argv) == 0

    assert (tmp_path / "part" / "runs.jsonl").exists()
    assert not (elsewhere / "part").exists() and not (elsewhere / "logs").exists()
    assert sessions[0].trajectory_dir == tmp_path / "part" / "trajectories"
