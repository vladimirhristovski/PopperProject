import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import popper_upgrade.serving.vllm as vllm_module
from cluster import preflight
from popper_upgrade.serving import gpu as gpu_module
from popper_upgrade.serving.gpu import (
    HEADROOM_GIB,
    POLL_INTERVAL_S,
    POLL_LIMIT_S,
    GpuBusy,
    GpuMemory,
    gpu_processes,
    query_gpu_memory,
    visible_gpu,
    wait_for_gpu,
)
from popper_upgrade.tests.fakes import write_job

pytestmark = pytest.mark.real_probes


TOTAL_MIB = 81920


def _qwen_large():
    path = Path(__file__).resolve().parents[1] / "registry" / "models.json"
    return next(model for model in json.loads(path.read_text(encoding="utf-8")) if model["name"] == "qwen-large")


def _runner(stdout="", returncode=0, error=None, stderr=""):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if error:
            raise error
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    run.calls = calls
    return run


def _gib(mib):
    return mib / 1024


def test_visible_gpu_takes_the_first_token():
    assert visible_gpu({}) is None
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": ""}) is None
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": "2,3"}) == "2"
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": " 1 "}) == "1"
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": "GPU-abc123,GPU-def"}) == "GPU-abc123"
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": "MIG-9f1e"}) == "MIG-9f1e"
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": "-1"}) is None
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": "NoDevFiles"}) is None


def test_query_reads_total_and_free_in_gib():
    run = _runner("81920, 70000\n")

    memory = query_gpu_memory(run, {})

    assert memory == GpuMemory(80.0, _gib(70000), None)
    assert run.calls == [["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"]]


def test_cuda_visible_devices_selects_the_queried_gpu():
    run = _runner("81920, 70000\n")

    memory = query_gpu_memory(run, {"CUDA_VISIBLE_DEVICES": "1,0"})

    assert run.calls[0][-2:] == ["-i", "1"]
    assert memory.target == "1"


@pytest.mark.parametrize(
    "run",
    [
        _runner("[N/A], [N/A]\n"),
        _runner("81920, [N/A]\n"),
        _runner("81920, 70000\n", returncode=9),
        _runner("garbage\n"),
        _runner(""),
        _runner(error=FileNotFoundError("nvidia-smi")),
        _runner(error=TimeoutError("slow")),
    ],
)
def test_query_returns_none_when_memory_is_unreadable(run):
    assert query_gpu_memory(run, {"CUDA_VISIBLE_DEVICES": "MIG-9f1e"}) is None


def test_gpu_processes_lists_pid_name_and_memory():
    run = _runner("123, python, 4096\n456, /usr/bin/vllm, 30000\n")

    listed = gpu_processes(run, "0")

    assert listed == ["123 python 4096 MiB", "456 /usr/bin/vllm 30000 MiB"]
    assert run.calls[0] == [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
        "-i",
        "0",
    ]
    assert gpu_processes(_runner(error=OSError("x"))) == []
    plain = _runner("")
    assert gpu_processes(plain) == []
    assert "-i" not in plain.calls[0]
    assert gpu_processes(_runner("1, a, 2\n", returncode=1)) == []


def test_without_free_memory_plan_launch_is_unchanged():
    model = _qwen_large()

    assert vllm_module.plan_launch(model, 80.0) == vllm_module.plan_launch(model, 80.0, None)
    plan = vllm_module.plan_launch(model, 80.0)
    assert (plan["gpu_util"], plan["max_model_len"], plan["gpu_util_adapted"]) == (0.90, 65536, False)


def test_free_memory_lowers_util_and_keeps_context():
    plan = vllm_module.plan_launch(_qwen_large(), 80.0, _gib(70000))

    assert plan["gpu_util"] == 0.84
    assert plan["max_model_len"] == 65536
    assert plan["gpu_util_adapted"] is True
    assert plan["gpu_util_planned"] == 0.90


def test_full_free_memory_keeps_planned_util():
    plan = vllm_module.plan_launch(_qwen_large(), 80.0, _gib(TOTAL_MIB))

    assert plan["gpu_util"] == 0.90
    assert plan["max_model_len"] == 65536
    assert plan["gpu_util_adapted"] is False


def test_adapted_util_refuses_instead_of_clamping_context():
    model = _qwen_large()
    assert vllm_module.plan_launch(model, 80.0)["max_model_len"] == 65536

    with pytest.raises(vllm_module.LaunchError, match="free") as info:
        vllm_module.plan_launch(model, 80.0, 58.0)

    assert "run popper_upgrade.sif llama-anchor" in str(info.value)
    assert "65536" in str(info.value)


def test_nearly_no_free_memory_refuses():
    with pytest.raises(vllm_module.LaunchError):
        vllm_module.plan_launch(_qwen_large(), 80.0, HEADROOM_GIB)


def test_adapted_util_without_fit_data_only_lowers_util():
    plan = vllm_module.plan_launch({"name": "m", "served_model_id": "org/m"}, 80.0, 40.0)

    assert plan["gpu_util"] == 0.48
    assert plan["max_model_len"] == 16384


def _server(monkeypatch, memory, processes=()):
    monkeypatch.setattr(vllm_module, "query_gpu_memory", lambda: memory)
    monkeypatch.setattr(vllm_module, "gpu_processes", lambda target=None: list(processes))
    monkeypatch.setattr(vllm_module, "detect_vram_gb", lambda: 80.0)
    return vllm_module.ModelVllmServer("org/m", 8000, launch=_qwen_large())


def test_start_command_uses_the_adapted_util(monkeypatch, capsys):
    server = _server(monkeypatch, GpuMemory(80.0, _gib(70000), None))
    seen = {}

    class Dead:
        def poll(self):
            return 1

    monkeypatch.setattr(server, "_spawn", lambda cmd, env: seen.update(cmd=cmd) or Dead())

    assert server.start() is False
    cmd = seen["cmd"]
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.84"
    assert cmd[cmd.index("--max-model-len") + 1] == "65536"
    expected = "GPU has 68.4 GiB free of 80.0; using --gpu-memory-utilization 0.84 (planned 0.90)"
    assert expected in capsys.readouterr().out


def test_start_falls_back_to_static_util_when_free_memory_is_unknown(monkeypatch, capsys):
    server = _server(monkeypatch, None)
    seen = {}

    class Dead:
        def poll(self):
            return 1

    monkeypatch.setattr(server, "_spawn", lambda cmd, env: seen.update(cmd=cmd) or Dead())

    assert server.start() is False
    cmd = seen["cmd"]
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.90"
    out = capsys.readouterr().out
    assert "GPU free memory unknown; using static utilisation" in out
    assert "free of" not in out


def test_start_without_adaptation_prints_no_adaptation_line(monkeypatch, capsys):
    server = _server(monkeypatch, GpuMemory(80.0, _gib(TOTAL_MIB), None))
    monkeypatch.setattr(server, "_spawn", lambda cmd, env: SimpleNamespace(poll=lambda: 1))

    assert server.start() is False
    assert "free of" not in capsys.readouterr().out


def test_refusal_names_the_processes_holding_the_gpu(monkeypatch, capsys):
    holders = ["4242 python 20000 MiB", "4343 vllm 18000 MiB"]
    server, _ = _timed_server(monkeypatch, lambda: GpuMemory(80.0, 58.0, "0"), holders)
    monkeypatch.setattr(vllm_module.subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch"))

    assert server.start() is False

    out = capsys.readouterr().out
    assert "ERROR:" in out
    assert "4242 python 20000 MiB" in out and "4343 vllm 18000 MiB" in out


def test_preflight_reports_free_memory_in_its_detail(tmp_path, monkeypatch):
    job = write_job(tmp_path / "job", model=_qwen_large())
    monkeypatch.setattr(preflight, "_gpu_query", lambda: ("A100 80GB", 80.0))
    monkeypatch.setattr(preflight, "query_gpu_memory", lambda: GpuMemory(80.0, _gib(70000), None))

    check = preflight.check_gpu_memory(job)

    assert check["ok"] is True
    assert "65536-token context" in check["detail"]
    assert "68 GiB free" in check["detail"]


def test_preflight_fails_when_free_memory_cannot_hold_the_context(tmp_path, monkeypatch):
    job = write_job(tmp_path / "job", model=_qwen_large())
    monkeypatch.setattr(preflight, "_gpu_query", lambda: ("A100 80GB", 80.0))
    monkeypatch.setattr(preflight, "query_gpu_memory", lambda: GpuMemory(80.0, 58.0, None))
    monkeypatch.setattr(preflight, "gpu_processes", lambda target=None: [])
    clock = Clock()

    check = preflight.check_gpu_memory(job, sleep=clock.sleep, clock=clock)

    assert check["ok"] is False
    assert "free" in check["detail"]
    assert "popper_upgrade.sif llama-anchor" in check["detail"]


def test_preflight_without_free_memory_keeps_the_static_detail(tmp_path, monkeypatch):
    job = write_job(tmp_path / "job", model=_qwen_large())
    monkeypatch.setattr(preflight, "_gpu_query", lambda: ("A100 80GB", 80.0))
    monkeypatch.setattr(preflight, "query_gpu_memory", lambda: None)

    check = preflight.check_gpu_memory(job)

    assert check["ok"] is True
    assert "free" not in check["detail"]


def test_module_exposes_the_headroom_constant():
    assert gpu_module.HEADROOM_GIB == 1.0


def test_query_without_a_target_and_several_gpus_is_static_and_says_why():
    logs = []

    memory = query_gpu_memory(_runner("81920, 70000\n81920, 10000\n"), {}, log=logs.append)

    assert memory is None
    assert len(logs) == 1 and "2 GPUs" in logs[0] and "CUDA_VISIBLE_DEVICES" in logs[0]


def test_query_with_a_target_and_several_rows_keeps_the_first_row():
    run = _runner("81920, 70000\n81920, 10000\n")

    memory = query_gpu_memory(run, {"CUDA_VISIBLE_DEVICES": "0"}, log=lambda m: None)

    assert memory == GpuMemory(80.0, _gib(70000), "0")


def test_query_logs_nvidia_smi_stderr_and_return_code_on_failure():
    logs = []

    memory = query_gpu_memory(
        _runner("", returncode=9, stderr="NVIDIA-SMI has failed because it couldn't communicate\n"), {}, log=logs.append
    )

    assert memory is None
    assert len(logs) == 1
    assert "exit code 9" in logs[0] and "couldn't communicate" in logs[0]


def test_query_logs_an_unreadable_value_and_a_missing_binary():
    logs = []

    assert query_gpu_memory(_runner("81920, [N/A]\n"), {}, log=logs.append) is None
    assert query_gpu_memory(_runner(error=FileNotFoundError("nvidia-smi")), {}, log=logs.append) is None

    assert len(logs) == 2 and "FileNotFoundError" in logs[1]


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _readings(*free_mib):
    queue = list(free_mib)
    calls = []

    def query():
        calls.append(1)
        value = queue.pop(0) if len(queue) > 1 else queue[0]
        return GpuMemory(80.0, _gib(value), "0")

    query.calls = calls
    return query


def _attempt(model):
    return lambda memory: vllm_module.plan_launch(model, memory.total_gib, memory.free_gib)


def test_shortage_is_a_launch_error_subclass_so_the_server_start_already_handles_it():
    assert issubclass(GpuBusy, vllm_module.LaunchError)
    with pytest.raises(GpuBusy):
        vllm_module.plan_launch(_qwen_large(), 80.0, 58.0)
    with pytest.raises(GpuBusy):
        vllm_module.plan_launch(_qwen_large(), 80.0, HEADROOM_GIB)
    with pytest.raises(vllm_module.LaunchError) as info:
        vllm_module.plan_launch(_qwen_large(), 40.0)
    assert not isinstance(info.value, GpuBusy)


def test_wait_proceeds_when_memory_recovers_after_two_polls():
    clock = Clock()
    query = _readings(59000, 59000, TOTAL_MIB)
    logs = []

    memory, plan = wait_for_gpu(
        _attempt(_qwen_large()), query, lambda target: [], sleep=clock.sleep, clock=clock, say=logs.append
    )

    assert plan["max_model_len"] == 65536 and plan["gpu_util_adapted"] is False
    assert memory.free_gib == _gib(TOTAL_MIB)
    assert clock.sleeps == [POLL_INTERVAL_S, POLL_INTERVAL_S]
    assert len(query.calls) == 3
    assert len(logs) == 2 and all("checking again in 30 s" in line for line in logs)


def test_wait_gives_up_after_five_minutes_and_names_the_processes():
    clock = Clock()
    query = _readings(59000)
    seen = []

    def processes(target):
        seen.append(target)
        return ["4242 python 20000 MiB", "4343 vllm 18000 MiB"]

    with pytest.raises(GpuBusy) as info:
        wait_for_gpu(_attempt(_qwen_large()), query, processes, sleep=clock.sleep, clock=clock, say=lambda m: None)

    assert (POLL_INTERVAL_S, POLL_LIMIT_S) == (30, 300)
    assert clock.sleeps == [30] * 10
    assert len(query.calls) == 11
    assert seen == ["0"]
    assert "4242 python 20000 MiB" in str(info.value) and "4343 vllm 18000 MiB" in str(info.value)
    assert "65536" in str(info.value)


def test_wait_does_not_poll_for_other_refusals():
    clock = Clock()
    query = _readings(TOTAL_MIB)

    with pytest.raises(vllm_module.LaunchError) as info:
        wait_for_gpu(
            lambda memory: vllm_module.plan_launch(_qwen_large(), 40.0),
            query,
            lambda target: [],
            sleep=clock.sleep,
            clock=clock,
            say=lambda m: None,
        )

    assert not isinstance(info.value, GpuBusy)
    assert clock.sleeps == [] and len(query.calls) == 1


def test_wait_without_readable_memory_plans_once():
    clock = Clock()

    memory, plan = wait_for_gpu(
        lambda memory: vllm_module.plan_launch(_qwen_large(), 80.0),
        lambda: None,
        lambda target: [],
        sleep=clock.sleep,
        clock=clock,
        say=lambda m: None,
    )

    assert memory is None and plan["max_model_len"] == 65536 and clock.sleeps == []


def _timed_server(monkeypatch, query, processes=()):
    monkeypatch.setattr(vllm_module, "query_gpu_memory", query)
    monkeypatch.setattr(vllm_module, "gpu_processes", lambda target=None: list(processes))
    monkeypatch.setattr(vllm_module, "detect_vram_gb", lambda: 80.0)
    server = vllm_module.ModelVllmServer("org/m", 8000, launch=_qwen_large())
    clock = Clock()
    server.sleep, server.clock = clock.sleep, clock
    return server, clock


def test_start_waits_for_the_gpu_and_then_launches(monkeypatch, capsys):
    server, clock = _timed_server(monkeypatch, _readings(59000, 59000, TOTAL_MIB))
    seen = {}
    monkeypatch.setattr(server, "_spawn", lambda cmd, env: seen.update(cmd=cmd) or SimpleNamespace(poll=lambda: 1))

    assert server.start() is False

    assert clock.sleeps == [30, 30]
    assert seen["cmd"][seen["cmd"].index("--gpu-memory-utilization") + 1] == "0.90"
    assert "checking again in 30 s" in capsys.readouterr().out


def test_start_refuses_with_the_holders_when_the_gpu_never_frees_up(monkeypatch, capsys):
    holders = ["4242 python 20000 MiB"]
    server, clock = _timed_server(monkeypatch, _readings(59000), holders)
    monkeypatch.setattr(vllm_module.subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch"))

    assert server.start() is False

    out = capsys.readouterr().out
    assert clock.sleeps == [30] * 10
    assert out.count("4242 python 20000 MiB") == 1
    assert "ERROR:" in out


def test_preflight_polls_and_proceeds_when_memory_recovers(tmp_path, monkeypatch):
    job = write_job(tmp_path / "job", model=_qwen_large())
    clock = Clock()
    monkeypatch.setattr(preflight, "_gpu_query", lambda: ("A100 80GB", 80.0))
    monkeypatch.setattr(preflight, "query_gpu_memory", _readings(59000, 59000, TOTAL_MIB))
    monkeypatch.setattr(preflight, "gpu_processes", lambda target=None: [])

    check = preflight.check_gpu_memory(job, sleep=clock.sleep, clock=clock)

    assert check["ok"] is True and "retryable" not in check
    assert clock.sleeps == [30, 30]


def test_preflight_shortage_is_retryable_and_names_the_processes(tmp_path, monkeypatch):
    job = write_job(tmp_path / "job", model=_qwen_large())
    clock = Clock()
    monkeypatch.setattr(preflight, "_gpu_query", lambda: ("A100 80GB", 80.0))
    monkeypatch.setattr(preflight, "query_gpu_memory", _readings(59000))
    monkeypatch.setattr(preflight, "gpu_processes", lambda target=None: ["4242 python 20000 MiB"])

    check = preflight.check_gpu_memory(job, sleep=clock.sleep, clock=clock)

    assert check["ok"] is False and check["retryable"] is True
    assert "4242 python 20000 MiB" in check["detail"]
    assert clock.sleeps == [30] * 10


def test_preflight_static_refusal_is_not_retryable(tmp_path, monkeypatch):
    model = {**_qwen_large(), "serving": {**_qwen_large()["serving"], "weights_gb": 200}}
    job = write_job(tmp_path / "job", model=model)
    clock = Clock()
    monkeypatch.setattr(preflight, "_gpu_query", lambda: ("A100 80GB", 80.0))
    monkeypatch.setattr(preflight, "query_gpu_memory", _readings(TOTAL_MIB))

    check = preflight.check_gpu_memory(job, sleep=clock.sleep, clock=clock)

    assert check["ok"] is False and "retryable" not in check
    assert clock.sleeps == []


def test_preflight_uses_the_visible_gpus_total_instead_of_the_first_row(tmp_path, monkeypatch):
    job = write_job(tmp_path / "job", model=_qwen_large())
    monkeypatch.setattr(preflight, "_gpu_query", lambda: ("A100 40GB", 40.0))
    monkeypatch.setattr(preflight, "query_gpu_memory", lambda: GpuMemory(80.0, _gib(TOTAL_MIB), "1"))

    check = preflight.check_gpu_memory(job)

    assert check["ok"] is True
    assert "fits 80 GB" in check["detail"]
