import json
import os
import signal
from pathlib import Path

import pytest

from cluster import dispatch
from popper_upgrade.eval.run_experiment import ServerExited

KEYS = [("m", "baseline", f"h{i}", "x", i, False) for i in range(10)]
FOREVER = 10**9
FAST_LIVENESS = {"liveness_interval_s": 1.0, "liveness_failures": 1}


class Clock:
    def __init__(self):
        self.now = 0.0
        self.hooks = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        for hook in self.hooks:
            hook(self.now)


class FakeProc:
    def __init__(self, pid, clock, exit_at, ignore_term=False):
        self.pid = pid
        self.clock = clock
        self.exit_at = exit_at
        self.ignore_term = ignore_term
        self.returncode = None

    def poll(self):
        if self.returncode is None and self.clock() >= self.exit_at:
            self.returncode = 0
        return self.returncode


class Rig:
    def __init__(self, tmp_path, durations=None, workers=3, **options):
        self.clock = Clock()
        self.durations = durations or {}
        self.root = tmp_path / "parts"
        self.procs = {}
        self.calls = []
        self.start_times = {}
        self.max_live = 0
        self.kills = []
        self.finished = []
        self.ignore_term = set()
        self.dispatcher = dispatch.Dispatcher(
            workers,
            self.command_for,
            self.finished.append,
            popen=self.popen,
            clock=self.clock,
            sleep=self.clock.sleep,
            kill_group=self.kill_group,
            root=self.root,
            **options,
        )

    def command_for(self, key, part_dir, log_path):
        return ["worker", json.dumps(key), str(part_dir), str(log_path)]

    def popen(self, command, **kwargs):
        index = json.loads(command[1])[4]
        pid = 1000 + index
        proc = FakeProc(
            pid, self.clock, self.clock() + self.durations.get(index, 5), ignore_term=index in self.ignore_term
        )
        self.procs[pid] = proc
        self.calls.append((command, kwargs))
        self.start_times[index] = self.clock()
        self.max_live = max(self.max_live, sum(p.poll() is None for p in self.procs.values()))
        return proc

    def kill_group(self, pid, sig):
        self.kills.append((pid, sig))
        proc = self.procs[pid]
        if sig == signal.SIGTERM and proc.ignore_term:
            return
        proc.returncode = -int(sig)

    def run(self, keys=KEYS, may_start=None, stop_requested=None, alive=None):
        return self.dispatcher.run(keys, may_start or (lambda key: True), stop_requested, alive or (lambda: True))

    @property
    def started(self):
        return [tuple(json.loads(command[1])) for command, _ in self.calls]


def test_never_exceeds_worker_limit_and_keeps_expand_order(tmp_path):
    rig = Rig(tmp_path, workers=3)

    result = rig.run()

    assert rig.max_live == 3
    assert rig.started == KEYS
    assert {f.key for f in rig.finished} == set(KEYS)
    assert len(rig.finished) == 10 and result["finished"] == 10
    assert all(f.returncode == 0 and not f.timed_out for f in rig.finished)


def test_finished_carries_part_dir_derived_from_the_key(tmp_path):
    rig = Rig(tmp_path, workers=2)

    rig.run(KEYS[:2])

    assert {f.part_dir for f in rig.finished} == {rig.root / dispatch.part_id(key) for key in KEYS[:2]}
    assert all(isinstance(f, dispatch.Finished) for f in rig.finished)


def test_dynamic_queue_starts_next_when_any_child_exits(tmp_path):
    rig = Rig(tmp_path, durations={0: 10, 1: 10, 2: 3, 3: 10, 4: 10}, workers=3)

    rig.run(KEYS[:5])

    assert rig.start_times == {0: 0.0, 1: 0.0, 2: 0.0, 3: 3.0, 4: 10.0}


def test_budget_gate_stops_dispatch_but_running_children_finish(tmp_path):
    rig = Rig(tmp_path, workers=2)
    asked = []

    def may_start(key):
        asked.append(key)
        return len(asked) <= 3

    result = rig.run(KEYS[:6], may_start=may_start)

    assert rig.started == KEYS[:3]
    assert len(rig.finished) == 3 and rig.kills == []
    assert result["finished"] == 3


def test_server_death_terminates_children_and_raises(tmp_path):
    rig = Rig(tmp_path, durations={i: FOREVER for i in range(10)}, workers=3, **FAST_LIVENESS)

    with pytest.raises(ServerExited):
        rig.run(alive=lambda: rig.clock() < 2)

    assert sorted(rig.kills) == [(1000, signal.SIGTERM), (1001, signal.SIGTERM), (1002, signal.SIGTERM)]
    assert len(rig.started) == 3 and rig.finished == []


def test_server_death_kills_children_that_ignore_sigterm(tmp_path):
    rig = Rig(tmp_path, durations={i: FOREVER for i in range(10)}, workers=2, **FAST_LIVENESS)
    rig.ignore_term = {0, 1}

    with pytest.raises(ServerExited):
        rig.run(alive=lambda: rig.clock() < 2)

    assert (1000, dispatch.KILL_SIGNAL) in rig.kills and (1001, dispatch.KILL_SIGNAL) in rig.kills
    assert rig.clock() >= 2 + dispatch.TERM_GRACE_S


def test_stop_requested_terminates_children_and_records_them_stale(tmp_path):
    rig = Rig(tmp_path, durations={i: FOREVER for i in range(10)}, workers=3)

    result = rig.run(stop_requested=lambda: rig.clock() >= 2)

    assert sorted(rig.kills) == [(1000, signal.SIGTERM), (1001, signal.SIGTERM), (1002, signal.SIGTERM)]
    assert result["stale"] == KEYS[:3] and rig.finished == []
    assert len(rig.started) == 3


def test_timeout_terminates_the_group_and_reports_timed_out(tmp_path):
    rig = Rig(tmp_path, durations={0: FOREVER, 1: 2}, workers=2, run_timeout_s=5)

    result = rig.run(KEYS[:2])

    by_key = {f.key: f for f in rig.finished}
    assert by_key[KEYS[0]].timed_out is True and by_key[KEYS[1]].timed_out is False
    assert rig.kills == [(1000, signal.SIGTERM)]
    assert result["timed_out"] == [KEYS[0]]


def test_timeout_escalates_to_kill_after_the_grace_period(tmp_path):
    rig = Rig(tmp_path, durations={0: FOREVER}, workers=1, run_timeout_s=5)
    rig.ignore_term = {0}

    rig.run(KEYS[:1])

    assert rig.kills == [(1000, signal.SIGTERM), (1000, dispatch.KILL_SIGNAL)]
    assert rig.finished[0].timed_out is True and rig.finished[0].returncode == -int(dispatch.KILL_SIGNAL)
    assert rig.clock() >= 5 + dispatch.TERM_GRACE_S


def test_timed_out_slot_is_reused_for_the_next_key(tmp_path):
    rig = Rig(tmp_path, durations={0: FOREVER}, workers=1, run_timeout_s=5)

    rig.run(KEYS[:3])

    assert rig.started == KEYS[:3] and len(rig.finished) == 3


def test_children_start_in_a_new_session_with_the_worker_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_UPLOAD_TOKEN", "secret")
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "secret")
    monkeypatch.setenv("PATH", "p")
    rig = Rig(tmp_path, workers=1)

    rig.run(KEYS[:1])

    kwargs = rig.calls[0][1]
    assert kwargs["start_new_session"] is True
    assert kwargs["env"]["OMP_NUM_THREADS"] == "1" and kwargs["env"]["PATH"] == "p"
    assert not {"HF_UPLOAD_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} & kwargs["env"].keys()


def test_children_run_in_their_part_dir_with_the_package_importable(tmp_path):
    rig = Rig(tmp_path, workers=1)

    rig.run(KEYS[:1])

    kwargs = rig.calls[0][1]
    part_dir = rig.root / dispatch.part_id(KEYS[0])
    assert Path(kwargs["cwd"]) == part_dir and part_dir.is_dir()
    assert str(Path(dispatch.__file__).resolve().parents[1]) in kwargs["env"]["PYTHONPATH"].split(os.pathsep)


def test_transient_liveness_failures_do_not_terminate_workers(tmp_path):
    rig = Rig(tmp_path, durations={i: 100 for i in range(3)}, workers=3)
    probes = []

    def alive():
        probes.append(rig.clock())
        return len(probes) not in (2, 3)

    result = rig.run(KEYS[:3], alive=alive)

    assert rig.kills == [] and result["finished"] == 3 and len(probes) >= 3


def test_three_consecutive_liveness_failures_terminate_workers(tmp_path):
    rig = Rig(tmp_path, durations={i: FOREVER for i in range(10)}, workers=3)
    probes = []

    def alive():
        probes.append(rig.clock())
        return rig.clock() < 25

    alive.exited = lambda: True

    with pytest.raises(ServerExited):
        rig.run(alive=alive)

    assert probes == [0.0, 30.0, 60.0, 90.0]
    assert sorted(rig.kills) == [(1000, signal.SIGTERM), (1001, signal.SIGTERM), (1002, signal.SIGTERM)]


def test_alive_is_probed_at_the_interval_not_every_tick(tmp_path):
    rig = Rig(tmp_path, durations={0: 100}, workers=1)
    probes = []

    rig.run(KEYS[:1], alive=lambda: probes.append(rig.clock()) or True)

    assert probes == [0.0, 30.0, 60.0, 90.0]


def test_command_gets_part_dir_and_log_under_the_root(tmp_path):
    rig = Rig(tmp_path, workers=1)

    rig.run(KEYS[:1])

    pid = dispatch.part_id(KEYS[0])
    command = rig.calls[0][0]
    assert Path(command[2]) == rig.root / pid and Path(command[3]) == rig.root / f"{pid}.log"


def test_does_not_sleep_when_nothing_is_running(tmp_path):
    rig = Rig(tmp_path, workers=2)
    sleeps = []
    rig.clock.hooks.append(sleeps.append)

    rig.run([])

    assert sleeps == [] and rig.calls == []


def test_exception_in_on_finished_terminates_children(tmp_path):
    rig = Rig(tmp_path, durations={0: 1, 1: FOREVER}, workers=2)

    def boom(finished):
        raise RuntimeError("merge failed")

    rig.dispatcher.on_finished = boom

    with pytest.raises(RuntimeError, match="merge failed"):
        rig.run(KEYS[:2])

    assert (1001, signal.SIGTERM) in rig.kills


def test_part_id_is_stable_and_distinct():
    assert dispatch.part_id(KEYS[0]) == dispatch.part_id(list(KEYS[0])) != dispatch.part_id(KEYS[1])
    assert len(dispatch.part_id(KEYS[0])) == 16


class FakeGate:
    def __init__(self, rig, verdict):
        self.rig = rig
        self.verdict = verdict
        self.calls = []

    def admit(self, pids):
        self.calls.append((self.rig.clock(), list(pids)))
        return self.verdict(self.rig.clock())


def test_gate_throttles_then_resumes_without_killing_or_clearing_the_queue(tmp_path):
    rig = Rig(tmp_path, durations={i: 10 for i in range(5)}, workers=3)
    gate = FakeGate(rig, lambda now: now >= 4)
    rig.dispatcher.gate = gate
    asked = []

    def may_start(key):
        asked.append(key)
        return True

    result = rig.run(KEYS[:5], may_start=may_start)

    assert [rig.start_times[i] for i in range(3)] == [0.0, 4.0, 4.0]
    assert rig.started == KEYS[:5] and result["finished"] == 5
    assert rig.kills == [] and asked == KEYS[:5]
    assert gate.calls[0] == (0.0, [1000]) and all(pids for _, pids in gate.calls)


def test_gate_never_blocks_the_first_worker_after_every_worker_has_exited(tmp_path):
    rig = Rig(tmp_path, durations={0: 3}, workers=2)
    rig.dispatcher.gate = FakeGate(rig, lambda now: now >= 5)

    result = rig.run(KEYS[:3])

    assert rig.start_times[1] == 3.0 and rig.start_times[2] == 5.0
    assert rig.started == KEYS[:3] and result["finished"] == 3 and rig.kills == []


def test_dispatcher_without_a_gate_fills_every_slot_in_one_tick(tmp_path):
    rig = Rig(tmp_path, workers=3)

    rig.run(KEYS[:3])

    assert rig.dispatcher.gate is None
    assert [rig.start_times[i] for i in range(3)] == [0.0, 0.0, 0.0] and rig.max_live == 3


def test_a_refused_budget_still_clears_the_queue_with_a_gate_present(tmp_path):
    rig = Rig(tmp_path, workers=1)
    rig.dispatcher.gate = FakeGate(rig, lambda now: True)
    asked = []

    def may_start(key):
        asked.append(key)
        return len(asked) <= 1

    rig.run(KEYS[:4], may_start=may_start)

    assert rig.started == KEYS[:1]
