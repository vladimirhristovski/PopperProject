from pathlib import Path

from cluster import resources

ADMIT_FRACTION = 0.85
PSI_LIMIT = 10.0
INACTIVE_MESSAGE = "memory gate inactive: no cgroup limit found"
KIB = 1024


def _gib(value):
    return f"{value / resources.GIB:.1f} GiB"


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def _children(proc, pid):
    try:
        tasks = list((Path(proc) / str(pid) / "task").iterdir())
    except OSError:
        return []
    return [int(child) for task in tasks for child in (_read(task / "children") or "").split() if child.isdigit()]


def _rss(proc, pid):
    for line in (_read(Path(proc) / str(pid) / "status") or "").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * KIB
    return 0


def live_rss(pids, proc="/proc"):
    found = {}
    for pid in pids:
        pending, seen, total = [pid], set(), 0
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            total += _rss(proc, current)
            pending.extend(_children(proc, current))
        found[pid] = total
    return found


class MemoryGate:
    def __init__(
        self,
        worker_mem=resources.WORKER_MEM,
        state=None,
        pressure=None,
        rss=live_rss,
        breakdown=None,
        log=print,
    ):
        self.estimate = worker_mem
        self.state = resources.memory_state if state is None else state
        self.pressure = resources.memory_pressure_avg10 if pressure is None else pressure
        self.rss = rss
        self.breakdown = resources.memory_breakdown if breakdown is None else breakdown
        self.log = log
        self.held = False
        self.warned = False
        self.explained = False

    def _transition(self, held, message):
        if held != self.held:
            self.held = held
            self.log(message)

    def _explain(self, directory):
        if self.explained:
            return
        self.explained = True
        parts = self.breakdown(directory)
        self.log(
            "memory gate stat: "
            + ", ".join(f"{name} {_gib(parts[name])}" for name in ("anon", "active_file", "inactive_file"))
        )

    def admit(self, live_pids):
        if not live_pids:
            return True
        state = self.state()
        if state is None:
            if not self.warned:
                self.warned = True
                self.log(INACTIVE_MESSAGE)
            return True
        found = self.rss(list(live_pids))
        observed = [found.get(pid, 0) for pid in live_pids]
        self.estimate = max(self.estimate, *observed)
        committed = state.working_set + sum(max(0, self.estimate - rss) for rss in observed)
        budget = round(state.limit * ADMIT_FRACTION)
        psi = self.pressure()
        admitted = committed + self.estimate <= budget and (psi is None or psi < PSI_LIMIT)
        pressure = "n/a" if psi is None else f"{psi:.2f}"
        self._transition(
            not admitted,
            f"memory gate {'resume' if admitted else 'hold'}: committed {_gib(committed)} + worker "
            f"{_gib(self.estimate)} vs budget {_gib(budget)} of {_gib(state.limit)}, pressure {pressure}",
        )
        if not admitted:
            self._explain(state.directory)
        return admitted
