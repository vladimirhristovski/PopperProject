import json
import os
import socket

import pytest

import popper_upgrade.models as models_module
from cluster import preflight
from cluster.parallel import build_parallel
from popper_upgrade.models import ServingError, serving_for
from popper_upgrade.serving import ports as ports_module
from popper_upgrade.serving.fake import USAGE
from popper_upgrade.serving.ports import SCAN_START, SCAN_STOP, choose_ports, port_free
from popper_upgrade.serving.usage import UsageCounter
from popper_upgrade.tests.fakes import VLLM_MODEL, FakeEmbedder, post_chat, write_job


def _hold(port, host="0.0.0.0"):
    sock = socket.socket()
    if os.name != "nt":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(1)
    return sock


def _free_base():
    for _ in range(200):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            base = probe.getsockname()[1]
        if base + 2 < 65535 and all(port_free(port) for port in range(base, base + 3)):
            return base
    raise RuntimeError("no free block")


@pytest.fixture
def row():
    base = _free_base()
    return {**VLLM_MODEL, "port": base + 1}


@pytest.fixture
def held():
    socks = []
    yield lambda port, host="0.0.0.0": socks.append(_hold(port, host))
    for sock in socks:
        sock.close()


def test_default_ports_are_used_when_free(row):
    assert tuple(choose_ports(row)) == (row["port"] - 1, row["port"], row["port"] + 1)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_busy_preferred_ports_move_to_the_next_free_block(row, held, offset):
    held(row["port"] + offset, "127.0.0.1")

    chosen = choose_ports(row)

    assert chosen.usage == chosen.vllm + 1 and chosen.stock == chosen.vllm + 2
    assert SCAN_START <= chosen.vllm < SCAN_STOP
    assert all(port_free(port) for port in chosen)


def test_a_port_held_on_all_interfaces_counts_as_busy(row, held):
    held(row["port"], "0.0.0.0")

    assert port_free(row["port"]) is False
    assert choose_ports(row).usage != row["port"]


def test_scan_skips_blocks_with_a_busy_port(row, held):
    held(row["port"], "0.0.0.0")
    first = choose_ports(row)
    held(first.stock, "0.0.0.0")

    second = choose_ports(row)

    assert second.vllm > first.vllm
    assert set(second).isdisjoint({row["port"], first.stock})


def test_skipped_blocks_are_not_chosen_again(row):
    first = choose_ports(row)

    assert choose_ports(row, skip=[first]) != first


def test_serving_for_answers_with_the_usage_port_occupied(row, held, monkeypatch):
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    held(row["port"], "0.0.0.0")

    with serving_for(row) as counter:
        body = json.loads(post_chat(counter.port, {"model": row["served_model_id"], "messages": []}))

        assert counter.port != row["port"]
        assert counter.upstream_port not in (None, row["port"] + 1)
        assert body["choices"][0]["message"]["content"]
        assert counter.snapshot() == (USAGE["prompt_tokens"], USAGE["completion_tokens"])


def test_serving_for_uses_the_default_ports_when_free(row, monkeypatch):
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")

    with serving_for(row) as counter:
        assert (counter.port, counter.upstream_port) == (row["port"], row["port"] + 1)


def test_serving_for_names_the_chosen_ports(row, monkeypatch, capsys):
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")

    with serving_for(row):
        pass

    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Serving ports")]
    assert lines == [f"Serving ports: vLLM {row['port'] - 1}, usage proxy {row['port']}, stock proxy {row['port'] + 1}"]


def test_a_lost_bind_race_retries_once_with_a_new_block(row, held, monkeypatch):
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    held(row["port"] - 1, "0.0.0.0")
    real = models_module.choose_ports
    calls = []

    def racing(model, skip=()):
        calls.append(list(skip))
        if not calls[1:]:
            return ports_module.ServingPorts(row["port"] - 1, row["port"], row["port"] + 1)
        return real(model, skip)

    monkeypatch.setattr(models_module, "choose_ports", racing)

    with serving_for(row) as counter:
        post_chat(counter.port, {"model": row["served_model_id"], "messages": []})
        assert counter.port != row["port"]

    assert len(calls) == 2 and calls[1] == [(row["port"] - 1, row["port"], row["port"] + 1)]


def test_a_second_lost_bind_race_raises(row, held, monkeypatch):
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    held(row["port"] - 1, "0.0.0.0")
    monkeypatch.setattr(
        models_module,
        "choose_ports",
        lambda model, skip=(): ports_module.ServingPorts(row["port"] - 1, row["port"], row["port"] + 1),
    )

    with pytest.raises(ServingError, match="ports"), serving_for(row):
        pytest.fail("serving must not start")


def test_preflight_model_answers_with_the_default_ports_taken(row, held, monkeypatch, tmp_path):
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    monkeypatch.setattr(preflight, "Embedder", FakeEmbedder)
    for port in (row["port"] - 1, row["port"], row["port"] + 1):
        held(port, "0.0.0.0")
    job = write_job(tmp_path / "job", port=row["port"])

    result = preflight.check_model_answers(job)

    assert result["ok"] is True
    assert "answered" in result["detail"]


def test_serving_counter_carries_the_upstream_port():
    assert UsageCounter().upstream_port is None


def test_build_parallel_resolves_a_callable_upstream_port(tmp_path):
    from popper_upgrade.tests.test_parallel import JOB, KEY, MODEL, Rig

    rig = Rig(tmp_path)
    run = build_parallel(
        JOB,
        rig.bundle,
        rig.bundle.parent,
        rig.workers,
        rig.hf,
        rig.bundle / "frozen_snapshot.json",
        MODEL,
        lambda: 9555,
        dispatcher_options=rig.options,
    )

    rig.run(run, [KEY])

    command = rig.commands[0]
    assert dict(zip(command[3::2], command[4::2], strict=True))["--upstream-port"] == "9555"


def test_a_port_in_time_wait_counts_as_free():
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port))
    accepted, _ = server.accept()
    accepted.close()
    client.close()
    server.close()

    assert port_free(port) is True


def test_a_listening_socket_counts_as_busy():
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        assert port_free(server.getsockname()[1]) is False
    finally:
        server.close()
