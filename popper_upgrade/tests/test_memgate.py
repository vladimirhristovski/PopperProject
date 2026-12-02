from pathlib import Path

import pytest

from cluster import memgate
from cluster.resources import GIB, MemoryState

pytestmark = pytest.mark.real_probes


LIMIT = 100 * GIB
WORKER = 10 * GIB


def _state(working_set):
    return lambda: MemoryState(LIMIT, int(working_set * GIB), Path("cg"))


class Rig:
    def __init__(self, working_set=0.0, rss=None, psi=None, state=None):
        self.working_set = working_set
        self.rss = rss or {}
        self.psi = psi
        self.logs = []
        self.gate = memgate.MemoryGate(
            worker_mem=WORKER,
            state=state or (lambda: _state(self.working_set)()),
            pressure=lambda: self.psi,
            rss=lambda pids: {pid: int(self.rss.get(pid, 0) * GIB) for pid in pids},
            breakdown=lambda directory: {"anon": 0, "active_file": 0, "inactive_file": 0},
            log=self.logs.append,
        )

    def admit(self):
        return self.gate.admit(list(self.rss))


def test_gate_counts_unramped_headroom_and_always_admits_one():
    rig = Rig(working_set=60, rss={101: 2, 102: 2})
    naive = rig.working_set + WORKER / GIB
    assert naive <= LIMIT / GIB * memgate.ADMIT_FRACTION
    assert rig.admit() is False

    rig.rss = {101: 4, 102: 4}
    assert rig.admit() is True

    rig.working_set = 60
    rig.rss = {101: 4, 102: 4, 103: 4}
    assert rig.admit() is False

    rig.working_set = 99
    rig.rss = {}
    assert rig.gate.admit([]) is True


def test_admit_boundary_is_inclusive_at_the_fraction_of_the_limit():
    rig = Rig(working_set=75, rss={101: 10})
    assert rig.admit() is True
    rig.working_set = 75.01
    assert rig.admit() is False


def test_thresholds_are_the_planned_constants():
    assert memgate.ADMIT_FRACTION == 0.85 and memgate.PSI_LIMIT == 10.0


def test_pressure_at_or_above_the_limit_holds_and_below_admits():
    rig = Rig(working_set=10, rss={101: 10})
    rig.psi = 9.99
    assert rig.admit() is True
    rig.psi = 10.0
    assert rig.admit() is False
    rig.psi = None
    assert rig.admit() is True


def test_estimate_follows_the_largest_observed_worker_rss():
    rig = Rig(working_set=71, rss={101: 14})
    assert rig.admit() is True
    rig.working_set = 72
    assert rig.admit() is False
    rig.working_set = 72
    rig.rss = {101: 3}
    assert rig.admit() is False
    rig.working_set = 60
    rig.rss = {101: 14}
    assert rig.admit() is True


def test_estimate_starts_at_the_reserved_worker_memory():
    rig = Rig(working_set=74, rss={101: 10})
    assert rig.admit() is True
    rig.rss = {101: 0}
    rig.working_set = 66
    assert rig.admit() is False


def _proc(tmp_path, entries):
    proc = tmp_path / "proc"
    for pid, (rss_kib, children) in entries.items():
        task = proc / str(pid) / "task" / str(pid)
        task.mkdir(parents=True)
        (proc / str(pid) / "status").write_text(f"Name:\tx\nVmRSS:\t{rss_kib} kB\n")
        (task / "children").write_text(" ".join(str(child) for child in children))
    return proc


def test_rss_counts_each_worker_and_its_descendants_only(tmp_path):
    kib = GIB // 1024
    proc = _proc(
        tmp_path,
        {101: (3 * kib, [150]), 150: (4 * kib, [151]), 151: (1 * kib, []), 160: (50 * kib, [])},
    )
    gate = memgate.MemoryGate(
        worker_mem=WORKER,
        state=_state(73),
        pressure=lambda: None,
        rss=lambda pids: memgate.live_rss(pids, proc),
        log=lambda m: None,
    )
    assert memgate.live_rss([101], proc) == {101: 8 * GIB}
    assert gate.admit([101]) is True
    gate.state = _state(73.5)
    assert gate.admit([101]) is False


def test_rss_never_reads_processes_outside_the_live_set(tmp_path, monkeypatch):
    kib = GIB // 1024
    proc = _proc(tmp_path, {101: (3 * kib, []), 160: (50 * kib, []), 170: (50 * kib, [])})
    opened = []
    real = memgate._read

    def spy(path):
        opened.append(str(path))
        return real(path)

    monkeypatch.setattr(memgate, "_read", spy)

    assert memgate.live_rss([101], proc) == {101: 3 * GIB}
    assert opened and all("160" not in path and "170" not in path for path in opened)


def test_rss_of_an_exited_worker_is_zero(tmp_path):
    assert memgate.live_rss([4242], tmp_path / "proc") == {4242: 0}


def test_missing_rss_is_treated_as_no_ramp_progress():
    gate = memgate.MemoryGate(
        worker_mem=WORKER, state=_state(66), pressure=lambda: None, rss=lambda pids: {}, log=lambda message: None
    )
    assert gate.admit([101]) is False


def test_inactive_without_a_limit_admits_and_logs_once():
    rig = Rig(state=lambda: None)
    for _ in range(3):
        assert rig.gate.admit([1, 2, 3]) is True
    assert rig.logs == ["memory gate inactive: no cgroup limit found"]


def test_hold_and_resume_are_each_logged_once_with_gib_numbers():
    rig = Rig(working_set=60, rss={101: 2, 102: 2})
    for _ in range(3):
        assert rig.admit() is False
    rig.rss = {101: 4, 102: 4}
    for _ in range(3):
        assert rig.admit() is True
    transitions = [line for line in rig.logs if not line.startswith("memory gate stat")]
    assert len(transitions) == 2
    assert transitions[0].startswith("memory gate hold") and "GiB" in transitions[0]
    assert transitions[1].startswith("memory gate resume") and "GiB" in transitions[1]


def test_empty_live_set_never_holds_even_when_over_the_limit():
    rig = Rig(working_set=99, psi=50.0)
    assert rig.gate.admit([]) is True
    assert rig.logs == []


def test_first_hold_logs_the_memory_stat_breakdown_once():
    breakdown = {"anon": 12 * GIB, "active_file": 3 * GIB, "inactive_file": GIB // 2}
    seen = []
    logs = []
    gate = memgate.MemoryGate(
        worker_mem=WORKER,
        state=_state(90),
        pressure=lambda: None,
        rss=lambda pids: {pid: 2 * GIB for pid in pids},
        breakdown=lambda directory: seen.append(directory) or breakdown,
        log=logs.append,
    )

    assert gate.admit([101]) is False
    gate.state = _state(10)
    assert gate.admit([101]) is True
    gate.state = _state(90)
    assert gate.admit([101]) is False

    stats = [line for line in logs if line.startswith("memory gate stat")]
    assert stats == ["memory gate stat: anon 12.0 GiB, active_file 3.0 GiB, inactive_file 0.5 GiB"]
    assert seen == [Path("cg")]
    assert logs.index(stats[0]) == logs.index(next(line for line in logs if "hold" in line)) + 1


def test_no_breakdown_is_logged_while_everything_is_admitted():
    logs = []
    gate = memgate.MemoryGate(
        worker_mem=WORKER,
        state=_state(10),
        pressure=lambda: None,
        rss=lambda pids: {pid: 2 * GIB for pid in pids},
        breakdown=lambda directory: pytest.fail("breakdown must only be read on a hold"),
        log=logs.append,
    )

    assert gate.admit([101]) is True
    assert logs == []
