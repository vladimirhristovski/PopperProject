import hashlib
import json
import os
import signal
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from cluster.worker import worker_environment
from popper_upgrade.eval.run_experiment import SERVER_PATIENCE_S, ServerExited

KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)
TERM_GRACE_S = 10.0
PART_ID_LENGTH = 16
LIVENESS_INTERVAL_S = 30.0
LIVENESS_FAILURES = 3
LIVENESS_TOLERANCE_S = SERVER_PATIENCE_S
PACKAGE_ROOT = str(Path(__file__).resolve().parents[1])


def part_id(run_key):
    canonical = json.dumps(list(run_key), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:PART_ID_LENGTH]


def _signal_group(pid, sig):
    try:
        if hasattr(os, "killpg"):
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


@dataclass
class Finished:
    key: tuple
    part_dir: Path
    returncode: int | None
    timed_out: bool


@dataclass
class _Child:
    key: tuple
    part_dir: Path
    proc: object
    started: float
    term_at: float | None = None
    killed: bool = False


class Dispatcher:
    def __init__(
        self,
        workers,
        command_for,
        on_finished,
        popen=subprocess.Popen,
        clock=time.monotonic,
        sleep=time.sleep,
        run_timeout_s=8 * 3600,
        poll_s=1.0,
        env=None,
        kill_group=None,
        root=Path("parts"),
        liveness_interval_s=LIVENESS_INTERVAL_S,
        liveness_failures=LIVENESS_FAILURES,
        gate=None,
        liveness_tolerance_s=None,
    ):
        self.workers = workers
        self.command_for = command_for
        self.on_finished = on_finished
        self.popen = popen
        self.clock = clock
        self.sleep = sleep
        self.run_timeout_s = run_timeout_s
        self.poll_s = poll_s
        self.env = env
        self.kill_group = kill_group or _signal_group
        self.root = Path(root).absolute()
        self.liveness_interval_s = liveness_interval_s
        self.liveness_failures = liveness_failures
        self.liveness_tolerance_s = LIVENESS_TOLERANCE_S if liveness_tolerance_s is None else liveness_tolerance_s
        self.gate = gate

    def run(self, pending, may_start, stop_requested, alive):
        queue = deque(tuple(key) for key in pending)
        live = []
        result = {"started": [], "finished": 0, "timed_out": [], "stale": []}
        next_probe = self.clock()
        failures = 0
        down_since = None
        exited = getattr(alive, "exited", None)
        try:
            while queue or live:
                self._reap(live, result)
                if stop_requested is not None and stop_requested():
                    result["stale"] = [child.key for child in live]
                    self._terminate(live)
                    break
                if self.clock() >= next_probe:
                    next_probe = self.clock() + self.liveness_interval_s
                    if alive():
                        failures, down_since = 0, None
                    else:
                        failures += 1
                        down_since = self.clock() if down_since is None else down_since
                    if failures >= self.liveness_failures and (
                        (exited is not None and exited()) or self.clock() - down_since >= self.liveness_tolerance_s
                    ):
                        count = len(live)
                        self._terminate(live)
                        raise ServerExited(
                            f"the vLLM server did not respond to {failures} consecutive checks; "
                            f"terminated {count} running workers"
                        )
                if not failures:
                    self._fill(queue, live, may_start, result)
                self._enforce_timeouts(live)
                if live or queue:
                    self.sleep(self.poll_s)
        except BaseException:
            self._terminate(live)
            raise
        return result

    def _fill(self, queue, live, may_start, result):
        while queue and len(live) < self.workers:
            if self.gate is not None and live and not self.gate.admit([child.proc.pid for child in live]):
                return
            if not may_start(queue[0]):
                queue.clear()
                return
            key = queue.popleft()
            live.append(self._start(key))
            result["started"].append(key)

    def _start(self, key):
        pid = part_id(key)
        part_dir = self.root / pid
        log_path = self.root / f"{pid}.log"
        part_dir.mkdir(parents=True, exist_ok=True)
        env = worker_environment(os.environ if self.env is None else self.env)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (PACKAGE_ROOT, env.get("PYTHONPATH"))))
        with log_path.open("ab") as log:
            proc = self.popen(
                self.command_for(key, part_dir, log_path),
                start_new_session=True,
                cwd=part_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return _Child(key, part_dir, proc, self.clock())

    def _reap(self, live, result):
        for child in [c for c in live if c.proc.poll() is not None]:
            live.remove(child)
            timed_out = child.term_at is not None
            result["finished"] += 1
            if timed_out:
                result["timed_out"].append(child.key)
            self.on_finished(Finished(child.key, child.part_dir, child.proc.poll(), timed_out))

    def _enforce_timeouts(self, live):
        now = self.clock()
        for child in live:
            if child.term_at is None:
                if now - child.started >= self.run_timeout_s:
                    child.term_at = now
                    self.kill_group(child.proc.pid, signal.SIGTERM)
            elif not child.killed and now - child.term_at >= TERM_GRACE_S:
                child.killed = True
                self.kill_group(child.proc.pid, KILL_SIGNAL)

    def _terminate(self, live):
        targets = [child for child in live if child.proc.poll() is None]
        for child in targets:
            self.kill_group(child.proc.pid, signal.SIGTERM)
        deadline = self.clock() + TERM_GRACE_S
        while self.clock() < deadline and any(child.proc.poll() is None for child in targets):
            self.sleep(self.poll_s)
        for child in targets:
            if child.proc.poll() is None:
                self.kill_group(child.proc.pid, KILL_SIGNAL)
        live.clear()
