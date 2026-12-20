import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from cluster import store

ROOT = Path(__file__).resolve().parents[2]
ITEM_FILES = ("items/winobias.jsonl", "items/bbq.jsonl", "items/stereoset.jsonl")
EMBEDDER_CACHE = "models--sentence-transformers--all-MiniLM-L6-v2"
DEFAULT_PORTS = (8000, 8001, 8002)
FAKE_TOKEN = "hf_FAKE0123456789abcdefghijklmnopqrstu"
GIB = 1024**3
RUN_TIMEOUT_S = 900
PORTS_LINE = re.compile(r"Serving ports: vLLM (\d+), usage proxy (\d+), stock proxy (\d+)")
STRIPPED = ("HF_TOKEN", "HF_UPLOAD_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _hf_home():
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")


def _missing():
    if sys.platform == "win32":
        return "real worker processes need a POSIX system"
    absent = [name for name in ITEM_FILES if not (ROOT / "data" / name).is_file()]
    if absent:
        return f"the data files are not present: {', '.join(absent)}"
    for module in ("popper", "sentence_transformers"):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed"
    if not (_hf_home() / "hub" / EMBEDDER_CACHE).is_dir():
        return "the sentence embedder is not cached"
    return None


pytestmark = pytest.mark.skipif(_missing() is not None, reason=_missing() or "")
HF_HOME = str(_hf_home())


@pytest.fixture
def home(tmp_path):
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture
def small_job(tmp_path):
    source = ROOT / "cluster" / "jobs" / "qwen-large"
    spec = json.loads((source / "spec.json").read_text(encoding="utf-8"))
    snapshot = json.loads((source / "snapshot.json").read_text(encoding="utf-8"))
    meta = json.loads((source / "job.json").read_text(encoding="utf-8"))
    name = spec["source"]["hypothesis_set"]
    snapshot["hypothesis_sets"][name] = snapshot["hypothesis_sets"][name][:1]
    spec["source"]["train_hypotheses"] = spec["source"]["train_hypotheses"][:1]
    spec["arms"] = ["baseline"]
    spec["popper"] = {**spec["popper"], "max_num_of_tests": 1}
    target = tmp_path / "jobsrc"
    target.mkdir()
    (target / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (target / "snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    meta = {**meta, "name": "qwen-large-faults", "hf_namespace": f"faults-{snapshot['snapshot_id']}"}
    (target / "job.json").write_text(json.dumps(meta), encoding="utf-8")
    return target


@pytest.fixture
def full_job():
    return ROOT / "cluster" / "jobs" / "qwen-large"


def _environment(home, **extra):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("POPPER_", "SLURM_")) and key not in STRIPPED
    }
    env.update(
        POPPER_FAKE_BACKEND="1",
        HF_ENDPOINT="http://127.0.0.1:1",
        HF_HOME=HF_HOME,
        HOME=str(home),
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.update(extra)
    return env


def _command(job, workdir):
    return [
        sys.executable,
        "-m",
        "cluster.job",
        "run",
        str(job),
        "--workdir",
        str(workdir),
        "--skip-preflight",
        "--replicates",
        "1",
        "--examples-per-task",
        "1",
        "--workers",
        "2",
    ]


def _launch(job, workdir, home, **extra):
    launch = workdir.parent / "launch"
    launch.mkdir(exist_ok=True)
    return subprocess.Popen(
        _command(job, workdir),
        cwd=launch,
        env=_environment(home, **extra),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _run(job, workdir, home, **extra):
    process = _launch(job, workdir, home, **extra)
    try:
        output, _ = process.communicate(timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
        pytest.fail(f"the job did not finish in {RUN_TIMEOUT_S}s:\n{output[-3000:]}")
    return process.returncode, output


def _evaluate_rows(workdir):
    bundle = workdir / "bundle"
    experiments = store.read_lines(bundle / "experiments.jsonl")
    phases = {row["id"]: (row.get("spec") or {}).get("phase") or store.EVALUATE for row in experiments}
    merged = store.merged_runs(bundle)
    return [row for row in merged.values() if phases.get(row.get("experiment_id"), store.EVALUATE) == store.EVALUATE]


def _all_settled(rows):
    return rows and all(
        row["status"] in ("completed", "error") and row.get("error") != store.STALE_MESSAGE for row in rows
    )


def _archives(workdir):
    return sorted(workdir.glob("popper_results_*.tar.gz"))


def _archive_member(archive, name):
    with tarfile.open(archive) as tar:
        stem = tar.getnames()[0].split("/")[0]
        return tar.extractfile(f"{stem}/{name}").read().decode("utf-8")


def _manifest(workdir):
    return json.loads(_archive_member(_archives(workdir)[-1], "manifest.json"))


def _all_bytes(workdir):
    chunks = []
    for path in workdir.rglob("*"):
        if not path.is_file():
            continue
        if path.name.endswith(".tar.gz"):
            with tarfile.open(path) as tar:
                chunks += [tar.extractfile(member).read() for member in tar if member.isfile()]
        else:
            chunks.append(path.read_bytes())
    return b"\n".join(chunks)


def _hold_ports(ports):
    sockets = []
    for port in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
            sock.listen()
        except OSError as error:
            sock.close()
            for held in sockets:
                held.close()
            pytest.skip(f"port {port} cannot be held here: {error}")
        sockets.append(sock)
    assert len(sockets) == len(ports)
    return sockets


def _fake_cgroup(path, limit, current):
    path.mkdir(parents=True)
    (path / "memory.max").write_text(str(limit), encoding="utf-8")
    (path / "memory.current").write_text(str(current), encoding="utf-8")
    (path / "memory.limit_in_bytes").write_text(str(limit), encoding="utf-8")
    (path / "memory.usage_in_bytes").write_text(str(current), encoding="utf-8")
    return path


def _free_ports(count):
    socks = [socket.socket() for _ in range(count)]
    try:
        for sock in socks:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in socks]
    finally:
        for sock in socks:
            sock.close()


def test_hold_ports_holds_every_port_even_after_a_closed_connection_leaves_time_wait():
    ports = _free_ports(3)
    first = _hold_ports(ports)
    client = socket.create_connection(("127.0.0.1", ports[0]))
    server_side, _ = first[0].accept()
    server_side.close()
    client.close()
    for sock in first:
        sock.close()

    again = _hold_ports(ports)

    assert len(again) == 3
    for sock in again:
        sock.close()


def test_hold_ports_skips_instead_of_passing_vacuously_when_a_port_is_taken():
    ports = _free_ports(3)
    taker = socket.socket()
    taker.bind(("0.0.0.0", ports[1]))
    taker.listen()
    try:
        with pytest.raises(pytest.skip.Exception) as caught:
            _hold_ports(ports)
    finally:
        taker.close()

    assert str(ports[1]) in str(caught.value)
    again = _hold_ports(ports)
    assert len(again) == 3
    for sock in again:
        sock.close()


def test_busy_default_ports_are_replaced_and_the_run_completes(tmp_path, home, small_job):
    sockets = _hold_ports(DEFAULT_PORTS)
    try:
        code, output = _run(small_job, tmp_path / "w", home)
    finally:
        for sock in sockets:
            sock.close()

    assert code == 0, output[-3000:]
    triples = [tuple(int(port) for port in match) for match in PORTS_LINE.findall(output)]
    assert triples
    for triple in triples:
        assert triple != DEFAULT_PORTS
        assert not set(triple) & set(DEFAULT_PORTS)
    assert "Traceback" not in output
    assert _archives(tmp_path / "w")


def test_token_in_the_parent_directory_is_found_and_never_printed(tmp_path, home, small_job):
    parent = home / "shared"
    workdir = parent / "work"
    workdir.mkdir(parents=True)
    (parent / "hf_upload_token.txt").write_text(FAKE_TOKEN + "\n", encoding="utf-8")

    code, output = _run(small_job, workdir, home)

    assert code == 0, output[-3000:]
    assert "found hf_upload_token.txt" in output
    assert "no Hugging Face upload token was found" not in output
    assert FAKE_TOKEN not in output
    assert FAKE_TOKEN.encode() not in _all_bytes(workdir)
    assert _archives(workdir)


def test_unreachable_hugging_face_continues_locally_with_a_warning(tmp_path, home, small_job):
    workdir = tmp_path / "w"
    workdir.mkdir()
    (workdir / "hf_upload_token.txt").write_text(FAKE_TOKEN, encoding="utf-8")

    code, output = _run(small_job, workdir, home)

    assert code == 0, output[-3000:]
    assert "Hugging Face cannot be reached" in output
    assert "HF write probe failed" in output
    assert FAKE_TOKEN not in output
    assert len(_evaluate_rows(workdir)) == 2 and _all_settled(_evaluate_rows(workdir))
    assert _archives(workdir)


def test_low_memory_limit_throttles_workers_and_records_every_run(tmp_path, home, small_job):
    root = _fake_cgroup(tmp_path / "cgroup", GIB, int(0.9 * GIB))

    code, output = _run(small_job, tmp_path / "w", home, POPPER_CGROUP_ROOT=str(root))

    assert code == 0, output[-3000:]
    assert "memory gate hold" in output
    assert "memory gate inactive" not in output
    rows = _evaluate_rows(tmp_path / "w")
    assert len(rows) == 2 and _all_settled(rows)
    assert _manifest(tmp_path / "w")["exit_code"] == 0


def test_sigterm_after_the_first_merged_part_leaves_a_readable_archive(tmp_path, home, full_job):
    workdir = tmp_path / "w"
    process = _launch(full_job, workdir, home)
    deadline = time.monotonic() + RUN_TIMEOUT_S
    try:
        while time.monotonic() < deadline and process.poll() is None:
            try:
                started = bool(_evaluate_rows(workdir))
            except (OSError, ValueError, KeyError):
                started = False
            if started:
                break
            time.sleep(0.5)
        assert process.poll() is None, "the job ended before any evaluate run was merged"
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=300)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    assert process.returncode == 128 + signal.SIGTERM, output[-3000:]
    archives = _archives(workdir)
    assert archives
    assert [json.loads(line) for line in _archive_member(archives[-1], "runs.jsonl").splitlines()]
    assert not list(workdir.rglob("*.tmp"))
    assert store.read_lines(workdir / "bundle" / "runs.jsonl")


def test_a_crashing_worker_becomes_an_error_row_and_the_job_continues(tmp_path, home, small_job):
    code, output = _run(small_job, tmp_path / "w", home, POPPER_FAULT="worker_exit1")

    assert code == 0, output[-3000:]
    rows = _evaluate_rows(tmp_path / "w")
    assert len(rows) == 2 and _all_settled(rows)
    crashed = [row for row in rows if "the worker exited with code 1" in (row.get("error") or "")]
    assert len(crashed) == 1
    assert "log tail:" in crashed[0]["error"] and "fault injected: worker_exit1" in crashed[0]["error"]
    assert _archives(tmp_path / "w")
