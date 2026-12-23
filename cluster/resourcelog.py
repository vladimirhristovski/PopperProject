import json
import os
import threading
import time
from pathlib import Path

from cluster.resources import job_cgroup

RESOURCE_LOG = "resources.jsonl"
VLLM_MARK = "vllm.entrypoints"
WORKER_MARK = "cluster.worker"
KIB = 1024
NS_PER_US = 1000


def _first_int(*paths):
    for path in paths:
        try:
            return int(Path(path).read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            continue
    return None


def _cpu_usage_usec(dirs):
    try:
        for line in (dirs["v2"] / "cpu.stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("usage_usec"):
                return int(line.split()[1])
    except (KeyError, OSError, ValueError, IndexError):
        pass
    if "cpuacct" not in dirs:
        return None
    nanoseconds = _first_int(dirs["cpuacct"] / "cpuacct.usage")
    return None if nanoseconds is None else nanoseconds // NS_PER_US


def _memory_value(dirs, v2_name, v1_name):
    candidates = (("v2", v2_name), ("memory", v1_name))
    return _first_int(*(dirs[key] / name for key, name in candidates if key in dirs))


def _process(directory):
    try:
        command = (directory / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        group = int((directory / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[2])
        rss = 0
        uid = None
        for line in (directory / "status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * KIB
            elif line.startswith("Uid:"):
                uid = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return int(directory.name), group, command, rss, uid


def process_table(proc="/proc", uid=None):
    try:
        entries = [entry for entry in Path(proc).iterdir() if entry.name.isdigit()]
    except OSError:
        return None
    found = (process for process in map(_process, entries) if process is not None)
    return [process for process in found if uid is None or process[4] == uid]


def _group_rss(processes, leaders):
    return sum(rss for _, group, _, rss, _ in processes if group in leaders)


def _leaders(processes, mark):
    return {pid for pid, _, command, _, _ in processes if mark in command}


class ResourceLog:
    def __init__(
        self,
        workdir,
        interval=60,
        root="/sys/fs/cgroup",
        proc="/proc",
        clock=time.time,
        vllm_pid=None,
        workers=None,
        uid=None,
    ):
        self.path = Path(workdir) / RESOURCE_LOG
        self.interval = interval
        self.root = Path(root)
        self.proc = Path(proc)
        self.clock = clock
        self.vllm_pid = vllm_pid
        self.workers = workers
        self.uid = uid if uid is not None else (os.getuid() if hasattr(os, "getuid") else None)
        self._halt = threading.Event()
        self._thread = None

    def sample(self):
        processes = process_table(self.proc, self.uid)
        vllm_rss = worker_rss = running = None
        if processes is not None:
            vllm = {self.vllm_pid} if self.vllm_pid else _leaders(processes, VLLM_MARK)
            workers = _leaders(processes, WORKER_MARK)
            vllm_rss = _group_rss(processes, vllm) if vllm else None
            worker_rss = _group_rss(processes, workers)
            running = len(workers)
        if self.workers is not None:
            running = self.workers()
        dirs = job_cgroup(self.root, self.proc)
        return {
            "ts": self.clock(),
            "cgroup_memory_current": _memory_value(dirs, "memory.current", "memory.usage_in_bytes"),
            "cgroup_memory_peak": _memory_value(dirs, "memory.peak", "memory.max_usage_in_bytes"),
            "cgroup_cpu_usage_usec": _cpu_usage_usec(dirs),
            "vllm_rss_bytes": vllm_rss,
            "worker_rss_bytes": worker_rss,
            "workers_running": running,
        }

    def _append(self):
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(self.sample()) + "\n")
        except Exception:
            pass

    def _loop(self):
        while not self._halt.wait(self.interval):
            self._append()

    def start(self):
        if self._thread is None:
            self._append()
            self._thread = threading.Thread(target=self._loop, name="resource-log", daemon=True)
            self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._halt.set()
            self._thread.join()
            self._thread = None
