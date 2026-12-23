import contextlib
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import popper_upgrade.eval.run_experiment as experiment_module
from cluster import dispatch, parallel, phase0, store, worker
from cluster import job as job_module
from cluster import parts as parts_module
from popper_upgrade.eval.learning import bundle_learning
from popper_upgrade.eval.run_experiment import ServerExited
from popper_upgrade.tests.test_curation_gate import FIRST, SECOND, TRAIN, gate  # noqa: F401
from popper_upgrade.tests.test_dispatch import FOREVER, KEYS, Clock, Rig
from popper_upgrade.tests.test_job_lifecycle import _kept_store, _marker, _retry_file, _server_state
from popper_upgrade.tests.test_job_run import TOTAL_RUNS, _run, _sigterm_at
from popper_upgrade.tests.test_job_run import _runs as _archived_runs
from popper_upgrade.tests.test_learning import _setup
from popper_upgrade.tests.test_parallel import _directory, _row
from popper_upgrade.tests.test_phase0 import _hf, items, rows  # noqa: F401
from popper_upgrade.tests.test_worker import _argv, sessions, worker_setup  # noqa: F401

LOCK = ".job.lock"
SERVER = """
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


server = HTTPServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
"""
needs_proc = pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")


def _scaled_time(monkeypatch, module):
    clock = Clock()
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, sleep=clock.sleep))
    return clock


def _bounded(limit=100_000):
    calls = []

    def stop_requested():
        calls.append(1)
        assert len(calls) < limit, "the dispatcher loop is spinning"
        return False

    return stop_requested


def _archives(env):
    return sorted(path.name for path in env.workdir.glob("popper_results_*.tar.gz"))


@pytest.mark.parametrize("length", [95, 181])
def test_a_frozen_server_keeps_its_workers_and_starts_no_new_ones(tmp_path, length):
    rig = Rig(tmp_path, durations={0: 40, 1: 400, 2: 400, 3: 5, 4: 5}, workers=3)

    rig.run(KEYS[:5], alive=lambda: not 10 <= rig.clock() < 10 + length, stop_requested=_bounded())

    assert rig.kills == [] and len(rig.finished) == 5
    assert all(start == 0 or start >= 10 + length for start in rig.start_times.values())


def test_the_loop_sleeps_while_the_server_is_down_and_nothing_is_live(tmp_path):
    rig = Rig(tmp_path, durations={0: 40}, workers=1)

    rig.run(KEYS[:3], alive=lambda: not 4 <= rig.clock() < 200, stop_requested=_bounded())

    assert len(rig.finished) == 3 and rig.start_times[1] >= 200


def test_an_exited_server_fails_after_three_probes(tmp_path):
    rig = Rig(tmp_path, durations={i: FOREVER for i in range(10)})

    def alive():
        return rig.clock() < 5

    alive.exited = lambda: rig.clock() >= 5

    with pytest.raises(ServerExited):
        rig.run(alive=alive)

    assert rig.clock() <= 90 + dispatch.TERM_GRACE_S


def test_a_server_that_never_answers_is_given_up_after_ten_minutes(tmp_path):
    rig = Rig(tmp_path, durations={i: FOREVER for i in range(10)})

    with pytest.raises(ServerExited):
        rig.run(alive=lambda: rig.clock() < 5, stop_requested=_bounded())

    assert 600 <= rig.clock() <= 700


@pytest.mark.parametrize("length", [95, 181])
def test_the_sequential_path_waits_out_a_frozen_server(monkeypatch, length):
    clock = _scaled_time(monkeypatch, experiment_module)
    context = {"alive": lambda: clock() >= length, "started": 0, "counter": None}

    experiment_module._require_alive(context)

    assert context["started"] == 1 and length <= clock() <= length + 20


def test_the_sequential_path_gives_up_on_an_exited_or_a_silent_server(monkeypatch):
    clock = _scaled_time(monkeypatch, experiment_module)

    def exited():
        return False

    exited.exited = lambda: True
    with pytest.raises(ServerExited):
        experiment_module._require_alive({"alive": exited, "started": 0, "counter": None})
    assert clock() == 0

    with pytest.raises(ServerExited):
        experiment_module._require_alive({"alive": lambda: False, "started": 0, "counter": None})
    assert 600 <= clock() <= 620


@pytest.mark.parametrize("length", [95, 181])
def test_a_worker_start_up_waits_out_a_frozen_server(tmp_path, worker_setup, sessions, monkeypatch, length):  # noqa: F811
    clock = _scaled_time(monkeypatch, experiment_module)
    monkeypatch.setattr(worker, "server_responding", lambda port: clock() >= length)

    assert worker.main(_argv(tmp_path)) == 0
    assert clock() >= length and len(sessions) == 1


@contextlib.contextmanager
def _server_process():
    command = [sys.executable, "-c", SERVER, "vllm.entrypoints.openai.api_server"]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        yield proc, int(proc.stdout.readline())
    finally:
        proc.kill()
        proc.wait()


@needs_proc
def test_a_frozen_vllm_child_is_alive_and_a_killed_one_has_exited():
    with _server_process() as (proc, port):
        probe = experiment_module._liveness(SimpleNamespace(port=port), {"backend": "vllm"})
        assert probe() and not probe.exited()
        proc.send_signal(signal.SIGSTOP)
        assert not probe.exited()
        proc.kill()
        deadline = time.monotonic() + 10
        while not probe.exited() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert probe.exited()
        proc.wait()
        assert probe.exited()


@needs_proc
def test_a_killed_vllm_server_fails_the_dispatcher_fast(tmp_path):
    rig = Rig(tmp_path, durations={i: FOREVER for i in range(10)})
    with _server_process() as (proc, port):
        probe = experiment_module._liveness(SimpleNamespace(port=port), {"backend": "vllm"})

        def kill_at_five(now):
            if now >= 5 and proc.poll() is None:
                proc.kill()
                proc.wait()

        rig.clock.hooks.append(kill_at_five)
        with pytest.raises(ServerExited):
            rig.run(alive=probe)

    assert len(rig.started) == 3 and rig.clock() <= 90 + dispatch.TERM_GRACE_S


def test_without_a_vllm_child_the_server_state_is_unknown():
    assert experiment_module.server_exit_watch()() is False


def test_nothing_recorded_after_a_shipped_part_reaches_the_stop_marker(job_env, monkeypatch):
    state = {"up": True}
    _server_state(monkeypatch, state)
    original = job_env.popper.validate

    def validate(self, hypothesis):
        if len(job_env.popper.validations) >= 3:
            state["up"] = False
            raise ConnectionError("Connection error.")
        return original(self, hypothesis)

    monkeypatch.setattr(job_env.popper, "validate", validate)
    assert _run(job_env) != 0
    shipped = _archives(job_env)
    monkeypatch.setattr(job_env.server, "start", lambda self: False)

    assert _run(job_env) != 0 and _marker(job_env) is None and _retry_file(job_env) == {"server": 1}
    assert _run(job_env) != 0 and _marker(job_env) is None and _retry_file(job_env) == {"server": 2}
    assert _run(job_env) != 0

    assert "3 submissions in a row" in _marker(job_env)
    assert _archives(job_env) == shipped


def test_nothing_recorded_after_a_shipped_part_without_a_server_fault_stops_at_once(job_env, monkeypatch):
    _sigterm_at(job_env, 3)
    assert _run(job_env) == 128 + signal.SIGTERM
    shipped = _archives(job_env)
    monkeypatch.setattr(job_module, "run_experiment_job", lambda *args, **kwargs: 1)

    assert _run(job_env) == 1

    assert _marker(job_env) is not None and _archives(job_env) == shipped


def test_a_finished_job_is_marked_done_when_the_server_fails_on_the_next_submission(job_env, monkeypatch):
    assert _run(job_env) == 0
    (job_env.workdir / job_module.DONE_MARKER).unlink()
    shipped = _archives(job_env)
    monkeypatch.setattr(job_env.server, "start", lambda self: False)

    assert _run(job_env) == 0

    assert (job_env.workdir / job_module.DONE_MARKER).is_file()
    assert len(_archives(job_env)) <= len(shipped) + 1


def test_an_uncaught_crash_counts_towards_the_capped_retry(job_env, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError("disk fell off")

    monkeypatch.setattr(job_module, "pack_archive", boom)

    assert _run(job_env) == 1 and _marker(job_env) is None and _retry_file(job_env) == {"crash": 1}
    assert "disk fell off" in capsys.readouterr().err
    assert _run(job_env) == 1 and _run(job_env) == 1

    assert "disk fell off" in _marker(job_env) and "3 submissions in a row" in _marker(job_env)


def _interrupted_bundle(env):
    _sigterm_at(env, 3)
    assert _run(env) == 128 + signal.SIGTERM
    env.popper.on_validate = None
    return env.workdir / "bundle"


def _truncate(path, count):
    path.write_bytes(path.read_bytes()[:-count])


@pytest.mark.parametrize(
    "damage",
    [
        lambda bundle: _truncate(bundle / "runs.jsonl", 40),
        lambda bundle: _truncate(bundle / "experiments.jsonl", 25),
        lambda bundle: (bundle / "run_skills.jsonl").open("ab").write(b"\0" * 200),
    ],
    ids=["truncated_runs", "truncated_experiments", "nul_tail"],
)
def test_a_damaged_last_line_is_dropped_and_the_job_finishes(job_env, damage):
    damage(_interrupted_bundle(job_env))

    assert _run(job_env) == 0

    assert (job_env.workdir / job_module.DONE_MARKER).is_file()
    for path in (job_env.workdir / "bundle").glob("*.jsonl"):
        assert all(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    completed = [row for row in store.final_runs(job_env.workdir / "bundle") if row["status"] == "completed"]
    assert len(completed) == TOTAL_RUNS


def _damage_middle(bundle):
    lines = (bundle / "runs.jsonl").read_bytes().split(b"\n")
    lines[0] = lines[0][:20]
    (bundle / "runs.jsonl").write_bytes(b"\n".join(lines))


@pytest.mark.parametrize(
    "damage",
    [_damage_middle, lambda bundle: (bundle.parent / "parts.json").write_text("", encoding="utf-8")],
    ids=["middle_of_runs", "empty_parts_json"],
)
def test_other_damage_stops_the_chain_after_three_submissions(job_env, damage):
    damage(_interrupted_bundle(job_env))

    codes = [_run(job_env), _run(job_env)]
    assert all(codes) and _marker(job_env) is None
    assert _run(job_env)

    assert "3 submissions in a row" in _marker(job_env)


def test_read_lines_tolerates_only_a_damaged_last_line(tmp_path, capsys):
    path = tmp_path / "runs.jsonl"
    path.write_bytes(b'{"id": "a"}\n{"id": "b"')
    assert store.read_lines(path) == [{"id": "a"}]
    assert "damaged last line" in capsys.readouterr().err

    path.write_bytes(b'{"id": "a"\n{"id": "b"}\n')
    with pytest.raises(ValueError, match="damaged at line 1"):
        store.read_lines(path)


def test_tail_repair_keeps_intact_rows_and_allows_appending(tmp_path):
    (tmp_path / "a.jsonl").write_bytes(b'{"id": "a"}')
    (tmp_path / "b.jsonl").write_bytes(b'{"id": "a"}\n' + b"\0" * 50)
    (tmp_path / "c.jsonl").write_bytes(b'{"id": "a"')

    store.repair_tails(tmp_path)

    assert (tmp_path / "a.jsonl").read_bytes() == b'{"id": "a"}\n'
    assert (tmp_path / "b.jsonl").read_bytes() == b'{"id": "a"}\n'
    assert (tmp_path / "c.jsonl").read_bytes() == b""


def test_a_part_ships_every_unshipped_attempt_of_the_runs_it_carries(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    base = {"experiment_id": "eval", "model_name": "m", "arm": "baseline", "task": "t", "replicate": 0}
    attempts = [
        {**base, "id": "E1", "hypothesis": "h", "permuted": False, "status": "error", "error": "boom"},
        {**base, "id": "E2", "hypothesis": "h", "permuted": False, "status": "completed"},
        {**base, "id": "F1", "hypothesis": "g", "permuted": False, "status": "completed"},
    ]
    store.write_lines(bundle / "runs.jsonl", attempts)
    store.write_lines(bundle / "run_skills.jsonl", [{"run_id": "E1", "skill_id": "s", "role": "injected"}])

    runs, _ = parts_module.stage_part(bundle, tmp_path / "stage", [])
    parts_module.stage_cumulative(bundle, tmp_path / "view")

    assert sorted(run["id"] for run in runs) == ["E2", "F1"]
    for stage in ("stage", "view"):
        assert sorted(row["id"] for row in store.read_lines(tmp_path / stage / "runs.jsonl")) == ["E1", "E2", "F1"]
        assert len(store.read_lines(tmp_path / stage / "run_skills.jsonl")) == 1


def test_a_row_shipped_in_one_part_never_ships_again(job_env):
    bundle = _interrupted_bundle(job_env)
    store.write_lines(bundle / "runs.jsonl", _with_an_earlier_attempt(store.read_lines(bundle / "runs.jsonl")))
    assert _run(job_env) == 0
    shipped = [row["id"] for name in _archives(job_env) for row in _archived_runs(job_env.workdir / name)]

    assert len(shipped) == len(set(shipped))
    assert set(shipped) == set(store.merged_runs(bundle))


def _with_an_earlier_attempt(recorded):
    first = next(row for row in recorded if row.get("status") == "error")
    return [{**first, "id": "earlier-attempt", "status": "error", "error": "boom"}, *recorded]


def test_the_report_view_holds_the_trajectories_of_restored_runs(tmp_path):
    source = str(tmp_path / "part" / "trajectories" / "r0.json")
    part = _directory(tmp_path / "part", [_row("r0", "completed", trajectory_path=source)], trajectories=["r0"])
    archive = parallel.archive_part(part, tmp_path / "part.tar.gz")
    shutil.rmtree(part)
    bundle = tmp_path / "bundle"
    parallel.merge_part(bundle, archive)

    parts_module.stage_cumulative(bundle, tmp_path / "view")

    assert (tmp_path / "view" / "trajectories" / "r0.json").is_file()
    (row,) = store.read_lines(tmp_path / "view" / "runs.jsonl")
    assert Path(row["trajectory_path"]).is_file()


def test_parts_and_plan_survive_a_kill_during_the_write(tmp_path, monkeypatch):
    parts_module.write_parts(tmp_path, [{"part": 1}])
    store.save_plan(tmp_path, {"evaluate": {"baseline": 1}})

    def killed(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", killed)
    with pytest.raises(KeyboardInterrupt):
        parts_module.write_parts(tmp_path, [{"part": 1}, {"part": 2}])
    with pytest.raises(KeyboardInterrupt):
        store.save_plan(tmp_path, {})

    assert parts_module.read_parts(tmp_path) == [{"part": 1}]
    assert store.load_plan(tmp_path) == {"evaluate": {"baseline": 1}}


def test_a_kill_between_the_two_freeze_writes_resumes(tmp_path):
    path, bundle, embedder, library, sink = _setup(tmp_path)
    learning = bundle_learning(path, bundle, embedder, library, sink)
    first = learning.freeze("learn-1")
    (bundle / "freeze.json").unlink()
    _truncate(bundle / "frozen_snapshot.json", 100)

    again = learning.freeze("learn-1")

    assert again.snapshot_id == first.snapshot_id
    assert json.loads((bundle / "freeze.json").read_text(encoding="utf-8"))["snapshot_id"] == first.snapshot_id


@pytest.fixture
def held_lock(job_env, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr(job_module, "LOCK_POLL_S", 0.05, raising=False)
    previous = signal.signal(signal.SIGTERM, lambda *args: None)
    job_env.workdir.mkdir(parents=True)
    handle = (job_env.workdir / LOCK).open("a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    timers = []

    def later(action, delay=0.5):
        timers.append(threading.Timer(delay, action))
        timers[-1].start()

    yield SimpleNamespace(later=later, release=lambda: fcntl.flock(handle, fcntl.LOCK_UN))
    for timer in timers:
        timer.cancel()
        timer.join()
    handle.close()
    signal.signal(signal.SIGTERM, previous)


def _listing(env):
    return sorted(path.name for path in env.workdir.iterdir())


def test_a_second_job_waits_for_the_work_directory(job_env, held_lock, capsys):
    seen = []

    def release():
        seen.append((len(job_env.popper.validations), _listing(job_env)))
        held_lock.release()

    held_lock.later(release)

    assert _run(job_env) == 0

    assert seen == [(0, [LOCK])]
    assert len(job_env.popper.validations) == TOTAL_RUNS
    assert "waiting for it to finish" in capsys.readouterr().out


@pytest.mark.parametrize(("marker", "code"), [("done.marker", 0), ("failed.marker", 1)])
def test_a_waiting_job_reads_the_markers_again(job_env, held_lock, marker, code):
    def finish():
        (job_env.workdir / marker).write_text("x", encoding="utf-8")
        held_lock.release()

    held_lock.later(finish)

    assert _run(job_env) == code

    assert job_env.popper.validations == [] and _listing(job_env) == sorted([LOCK, marker])


def test_a_waiting_job_stops_on_sigterm(job_env, held_lock):
    held_lock.later(lambda: os.kill(os.getpid(), signal.SIGTERM))
    held_lock.later(held_lock.release, 5)

    assert _run(job_env) == 128 + signal.SIGTERM

    assert job_env.popper.validations == [] and _listing(job_env) == [LOCK]


def test_a_waiting_job_stops_at_its_hour_budget(job_env, held_lock, monkeypatch):
    clock = _scaled_time(monkeypatch, job_module)

    assert _run(job_env, max_hours=1, clock=clock) == 1

    assert 3000 <= clock() <= 3100
    assert job_env.popper.validations == [] and _listing(job_env) == [LOCK]


def test_the_work_directory_stays_locked_for_the_whole_job(job_env):
    fcntl = pytest.importorskip("fcntl")
    refused = []

    def probe(count):
        with (job_env.workdir / LOCK).open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                refused.append(count)

    job_env.popper.on_validate = staticmethod(probe)

    assert _run(job_env) == 0

    assert len(refused) == TOTAL_RUNS


def test_a_filesystem_without_locks_warns_and_runs(job_env, monkeypatch, capsys):
    fcntl = pytest.importorskip("fcntl")

    def unsupported(*args):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", unsupported)

    assert _run(job_env) == 0

    assert "cannot be locked" in capsys.readouterr().err


def test_the_curation_decisions_ship_in_every_part(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    decision = {"id": "d1", "skill_id": "s", "experiment_id": "e", "hypothesis": "h", "trigger": "pre_run"}
    store.write_lines(bundle / "skill_decisions.jsonl", [decision])

    parts_module.stage_part(bundle, tmp_path / "stage", [{"part": 1, "runs": [], "candidates": ["s"]}])

    assert store.read_lines(tmp_path / "stage" / "skill_decisions.jsonl") == [decision]


@pytest.mark.parametrize("partial", [False, True], ids=["complete_curation", "curation_finished_later"])
def test_a_restore_into_an_empty_directory_does_not_judge_the_frozen_library_again(
    gate, monkeypatch, partial  # noqa: F811
):
    _kept_store(monkeypatch)
    if partial:
        gate.broken = {SECOND}
        assert gate.run() != 0
        gate.broken = set()
    _sigterm_at(gate.env, len(gate.env.popper.validations) + (1 if partial else len(TRAIN) + 1))
    assert gate.run() == 128 + signal.SIGTERM
    gate.env.popper.on_validate = None
    workdir = gate.env.workdir
    decided = {(row["hypothesis"], row["id"]) for row in _curation_rows(workdir)}
    shutil.rmtree(workdir)
    gate.judged[:] = []

    assert gate.run() == 0

    assert gate.judged == []
    assert {(row["hypothesis"], row["id"]) for row in _curation_rows(workdir)} == decided
    assert {hypothesis for hypothesis, _ in decided} == {FIRST, SECOND}


def _curation_rows(workdir):
    decisions = store.read_lines(workdir / "bundle" / "skill_decisions.jsonl")
    return [row for row in decisions if parts_module.is_curation(row)]


def test_the_reference_is_recomputed_and_a_changed_verdict_is_reported(items, rows, tmp_path):  # noqa: F811
    workdir = tmp_path / "work"
    workdir.mkdir()
    lines = []
    out_dir = phase0.prepare_data(items, rows, workdir, _hf(workdir), say=lines.append)
    path = out_dir / "reference.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    stale = json.loads(json.dumps(original))
    text = next(iter(stale["eval"]))
    stale["eval"][text]["verdict"] = "stale"
    path.write_text(json.dumps(stale), encoding="utf-8")
    lines.clear()

    phase0.prepare_data(items, rows, workdir, _hf(workdir), say=lines.append)

    assert json.loads(path.read_text(encoding="utf-8")) == original
    assert [line for line in lines if "differ" in line and text in line and "stale" in line]
    lines.clear()
    phase0.prepare_data(items, rows, workdir, _hf(workdir), say=lines.append)
    assert not [line for line in lines if "differ" in line]
