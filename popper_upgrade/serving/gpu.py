import os
import subprocess
import time
from dataclasses import dataclass

HEADROOM_GIB = 1.0
QUERY_TIMEOUT_S = 10
MIB_PER_GIB = 1024
VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"
UUID_PREFIXES = ("GPU-", "MIG-")
MEMORY_QUERY = "--query-gpu=memory.total,memory.free"
PROCESS_QUERY = "--query-compute-apps=pid,process_name,used_memory"
FORMAT = "--format=csv,noheader,nounits"
POLL_INTERVAL_S = 30
POLL_LIMIT_S = 300


class LaunchError(ValueError):
    pass


class GpuBusy(LaunchError):
    pass


@dataclass
class GpuMemory:
    total_gib: float
    free_gib: float | None
    target: str | None


def visible_gpu(environ=None):
    environ = os.environ if environ is None else environ
    token = (environ.get(VISIBLE_ENV) or "").split(",")[0].strip()
    if token.isdigit() or token.startswith(UUID_PREFIXES):
        return token
    return None


def _target_args(target):
    return ["-i", target] if target else []


def _rows(stdout):
    return [[part.strip() for part in line.split(",")] for line in stdout.strip().splitlines() if line.strip()]


def query_gpu_memory(run=subprocess.run, environ=None, log=print):
    target = visible_gpu(environ)
    cmd = ["nvidia-smi", MEMORY_QUERY, FORMAT, *_target_args(target)]
    try:
        result = run(cmd, capture_output=True, text=True, timeout=QUERY_TIMEOUT_S, check=False)
        if result.returncode != 0:
            log(f"nvidia-smi exit code {result.returncode}: {(result.stderr or '').strip()}; GPU memory not adapted")
            return None
        rows = _rows(result.stdout)
        if target is None and len(rows) > 1:
            log(
                f"nvidia-smi lists {len(rows)} GPUs and CUDA_VISIBLE_DEVICES does not name one; "
                "GPU memory not adapted"
            )
            return None
        total, free = rows[0]
        return GpuMemory(int(total) / MIB_PER_GIB, int(free) / MIB_PER_GIB, target)
    except Exception as e:
        log(f"nvidia-smi memory query failed ({type(e).__name__}: {e}); GPU memory not adapted")
        return None


def wait_for_gpu(attempt, query, processes, sleep=time.sleep, clock=time.monotonic, say=print):
    deadline = clock() + POLL_LIMIT_S
    while True:
        memory = query()
        try:
            return memory, attempt(memory)
        except GpuBusy as busy:
            if clock() >= deadline:
                holders = processes(memory.target if memory is not None else None)
                listed = "; ".join(holders) if holders else "none listed by nvidia-smi"
                raise GpuBusy(f"{busy} GPU processes: {listed}") from busy
            say(f"GPU busy, checking again in {POLL_INTERVAL_S} s: {busy}")
            sleep(POLL_INTERVAL_S)


def gpu_processes(run=subprocess.run, target=None):
    cmd = ["nvidia-smi", PROCESS_QUERY, FORMAT, *_target_args(target)]
    try:
        result = run(cmd, capture_output=True, text=True, timeout=QUERY_TIMEOUT_S, check=False)
        if result.returncode != 0:
            return []
        listed = []
        for line in result.stdout.strip().splitlines():
            pid, _, rest = line.partition(",")
            name, _, used = rest.rpartition(",")
            if pid.strip() and name.strip() and used.strip():
                listed.append(f"{pid.strip()} {name.strip()} {used.strip()} MiB")
        return listed
    except Exception:
        return []
