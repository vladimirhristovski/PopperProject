import os
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3
MIB = 1024**2
VLLM_CPUS = 6
VLLM_MEM = 16 * GIB
JOB_CPUS = 1
JOB_MEM = 2 * GIB
WORKER_CPUS = 1
WORKER_MEM = 2 * GIB
DEFAULT_WORKERS = 8
UNLIMITED = 1 << 60
REFUSAL_LINES = ("#SBATCH --cpus-per-task=16", "#SBATCH --mem=64G")


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _mount(root, controller, combined):
    for name in (controller, combined, "cpu,cpuacct"):
        if (root / name).is_dir():
            return root / name
    return root / controller


def job_cgroup(root="/sys/fs/cgroup", proc="/proc"):
    root = Path(root)
    text = _read(Path(proc) / "self" / "cgroup")
    if text is None:
        return {
            "v2": root,
            "cpu": root / "cpu",
            "cpuacct": root / "cpuacct",
            "memory": root / "memory",
        }
    dirs = {}
    for line in text.splitlines():
        _, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        relative = path.lstrip("/")
        if not controllers:
            dirs["v2"] = root / relative
            continue
        for controller in controllers.split(","):
            if controller in ("cpu", "cpuacct", "memory"):
                dirs[controller] = _mount(root, controller, controllers) / relative
    return dirs


def _ancestors(directory, root):
    root = Path(root)
    while True:
        yield directory
        if directory == root or root not in directory.parents:
            return
        directory = directory.parent


def _directory_cpus(directory):
    text = _read(directory / "cpu.max")
    if text is not None:
        quota, _, period = text.partition(" ")
    else:
        quota = _read(directory / "cpu.cfs_quota_us")
        period = _read(directory / "cpu.cfs_period_us")
    quota, period = _int(quota), _int(period)
    if quota is None or period is None or quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def _quota_cpus(root, proc):
    dirs = job_cgroup(root, proc)
    found = [
        cpus
        for key in ("v2", "cpu")
        if key in dirs
        for directory in _ancestors(dirs[key], root)
        if (cpus := _directory_cpus(directory)) is not None
    ]
    return min(found, default=None)


def _slurm_cpus(environ):
    for name in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        value = _int(environ.get(name))
        if value and value > 0:
            return value
    return None


def _affinity_cpus():
    getter = getattr(os, "sched_getaffinity", None)
    return len(getter(0)) if getter else os.cpu_count() or 1


def effective_cpus(root="/sys/fs/cgroup", affinity=None, proc="/proc", environ=None):
    environ = os.environ if environ is None else environ
    available = len(affinity) if affinity is not None else _affinity_cpus()
    limit = _quota_cpus(root, proc)
    if limit is None:
        limit = _slurm_cpus(environ)
    return available if limit is None else min(available, limit)


def _directory_memory(directory):
    for name in ("memory.max", "memory.limit_in_bytes"):
        limit = _int(_read(directory / name))
        if limit is not None and 0 < limit < UNLIMITED:
            return limit
    return None


def _cgroup_memory(root, proc):
    dirs = job_cgroup(root, proc)
    found = [
        limit
        for key in ("v2", "memory")
        if key in dirs
        for directory in _ancestors(dirs[key], root)
        if (limit := _directory_memory(directory)) is not None
    ]
    return min(found, default=None)


def _slurm_memory(environ):
    per_node = _int(environ.get("SLURM_MEM_PER_NODE"))
    if per_node and per_node > 0:
        return per_node * MIB
    per_cpu = _int(environ.get("SLURM_MEM_PER_CPU"))
    cpus = _slurm_cpus(environ)
    if per_cpu and per_cpu > 0 and cpus:
        return per_cpu * cpus * MIB
    return None


def _meminfo_available(meminfo):
    text = _read(meminfo)
    for line in (text or "").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def _physical_memory():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 0


def memory_limit_bytes(root="/sys/fs/cgroup", meminfo="/proc/meminfo", proc="/proc", environ=None):
    environ = os.environ if environ is None else environ
    limit = _cgroup_memory(root, proc)
    if limit is None:
        limit = _slurm_memory(environ)
    if limit is None:
        limit = _meminfo_available(meminfo)
    return _physical_memory() if limit is None else limit


def worker_fit(cpus, mem_bytes, fake_backend=False):
    vllm_cpus, vllm_mem = (0, 0) if fake_backend else (VLLM_CPUS, VLLM_MEM)
    by_cpu = (cpus - vllm_cpus - JOB_CPUS) // WORKER_CPUS
    by_mem = (mem_bytes - vllm_mem - JOB_MEM) // WORKER_MEM
    fit = min(by_cpu, by_mem)
    return max(0, fit) if fake_backend else fit


@dataclass
class WorkerPlan:
    requested: int
    workers: int
    fit: int
    cpus: int
    mem_bytes: int
    refuse: bool
    message: str


def plan_workers(requested, cpus=None, mem_bytes=None, fake_backend=None):
    cpus = effective_cpus() if cpus is None else cpus
    mem_bytes = memory_limit_bytes() if mem_bytes is None else mem_bytes
    fake_backend = bool(os.environ.get("POPPER_FAKE_BACKEND")) if fake_backend is None else fake_backend
    fit = worker_fit(cpus, mem_bytes, fake_backend)
    if fake_backend:
        fit = max(fit, requested)
    refuse = fit < 1 and requested > 1
    workers = max(1, min(requested, fit))
    seen = f"{cpus} CPUs and {mem_bytes / GIB:.0f} GiB of memory"
    if refuse:
        message = (
            f"{requested} workers were requested but this allocation ({seen}) cannot hold the model server "
            f"and even one worker. Please request at least:\n" + "\n".join(REFUSAL_LINES)
        )
    elif fit < requested:
        message = f"{requested} workers were requested but {seen} fit {max(fit, 1)}; running {workers}"
    else:
        message = f"{workers} workers fit in {seen}"
    return WorkerPlan(requested, workers, fit, cpus, mem_bytes, refuse, message)
