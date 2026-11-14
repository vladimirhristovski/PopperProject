from cluster import resources


def test_cpus_take_the_smaller_of_affinity_and_v2_quota(tmp_path):
    (tmp_path / "cpu.max").write_text("200000 100000\n")
    assert resources.effective_cpus(tmp_path, affinity=range(32)) == 2
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert resources.effective_cpus(tmp_path, affinity=range(4)) == 4


def test_cpus_read_v1_quota(tmp_path):
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("400000\n")
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert resources.effective_cpus(tmp_path, affinity=range(32), proc=tmp_path / "noproc", environ={}) == 4


def test_cpus_ignore_an_unlimited_v1_quota(tmp_path):
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert resources.effective_cpus(tmp_path, affinity=range(6)) == 6


def test_cpus_fall_back_to_the_machine_count(tmp_path, monkeypatch):
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 3)
    monkeypatch.delattr(resources.os, "sched_getaffinity", raising=False)
    assert resources.effective_cpus(tmp_path) == 3


def test_memory_prefers_cgroup_then_meminfo(tmp_path):
    (tmp_path / "memory.max").write_text(str(8 * resources.GIB))
    assert resources.memory_limit_bytes(tmp_path, tmp_path / "none") == 8 * resources.GIB
    (tmp_path / "memory.max").write_text("max\n")
    info = tmp_path / "meminfo"
    info.write_text("MemAvailable:   1048576 kB\n")
    assert resources.memory_limit_bytes(tmp_path, info) == resources.GIB


def test_memory_reads_v1_limit_and_ignores_its_unlimited_value(tmp_path):
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "memory.limit_in_bytes").write_text(str(4 * resources.GIB))
    noproc = tmp_path / "noproc"
    assert resources.memory_limit_bytes(tmp_path, tmp_path / "none", proc=noproc, environ={}) == 4 * resources.GIB
    (tmp_path / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    info = tmp_path / "meminfo"
    info.write_text("MemAvailable:   2097152 kB\n")
    assert resources.memory_limit_bytes(tmp_path, info, proc=noproc, environ={}) == 2 * resources.GIB


def test_fit_formula():
    assert resources.worker_fit(16, 64 * resources.GIB) == 9
    assert resources.worker_fit(16, 20 * resources.GIB) == 1
    assert resources.worker_fit(2, 8 * resources.GIB) == -5
    assert resources.worker_fit(2, 8 * resources.GIB, fake_backend=True) == 1
    assert resources.worker_fit(0, 0, fake_backend=True) == 0
    assert resources.WORKER_MEM == 2 * resources.GIB
    assert resources.worker_fit(16, 64 * resources.GIB) >= 8


def test_plan_caps_warns_and_refuses():
    capped = resources.plan_workers(8, cpus=12, mem_bytes=64 * resources.GIB, fake_backend=False)
    assert (capped.workers, capped.refuse) == (5, False) and "5" in capped.message
    refused = resources.plan_workers(8, cpus=2, mem_bytes=8 * resources.GIB, fake_backend=False)
    assert refused.refuse and all(line in refused.message for line in resources.REFUSAL_LINES)
    serial = resources.plan_workers(1, cpus=2, mem_bytes=8 * resources.GIB, fake_backend=False)
    assert (serial.workers, serial.refuse) == (1, False)


def test_plan_reads_the_fake_backend_from_the_environment(monkeypatch):
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    plan = resources.plan_workers(2, cpus=2, mem_bytes=8 * resources.GIB)
    assert (plan.workers, plan.refuse) == (2, False)
    monkeypatch.delenv("POPPER_FAKE_BACKEND")
    assert resources.plan_workers(2, cpus=2, mem_bytes=8 * resources.GIB).refuse is True


def test_plan_without_a_cap_keeps_the_requested_workers():
    plan = resources.plan_workers(4, cpus=16, mem_bytes=64 * resources.GIB, fake_backend=False)
    assert (plan.workers, plan.fit, plan.refuse) == (4, 9, False)


def test_fake_backend_keeps_the_requested_workers_on_a_small_runner():
    for cpus in (1, 2, 4):
        plan = resources.plan_workers(2, cpus=cpus, mem_bytes=8 * resources.GIB, fake_backend=True)
        assert (plan.workers, plan.refuse) == (2, False)


def _proc_cgroup(tmp_path, text):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text(text, encoding="utf-8")
    return proc


def test_job_cgroup_v2_walks_up_to_the_tightest_limits(tmp_path):
    root = tmp_path / "cg"
    leaf = root / "job_1" / "step_0"
    leaf.mkdir(parents=True)
    (root / "job_1" / "cpu.max").write_text("400000 100000\n")
    (leaf / "cpu.max").write_text("max 100000\n")
    (root / "job_1" / "memory.max").write_text(str(32 * resources.GIB))
    (leaf / "memory.max").write_text(str(48 * resources.GIB))
    proc = _proc_cgroup(tmp_path, "0::/job_1/step_0\n")

    assert resources.effective_cpus(root, affinity=range(64), proc=proc) == 4
    assert resources.memory_limit_bytes(root, tmp_path / "none", proc=proc, environ={}) == 32 * resources.GIB


def test_job_cgroup_v2_ignores_limits_outside_the_job_path(tmp_path):
    root = tmp_path / "cg"
    (root / "job_1").mkdir(parents=True)
    (root / "other").mkdir()
    (root / "other" / "cpu.max").write_text("100000 100000\n")
    (root / "other" / "memory.max").write_text(str(resources.GIB))
    proc = _proc_cgroup(tmp_path, "0::/job_1\n")

    assert resources.effective_cpus(root, affinity=range(8), proc=proc) == 8


def test_job_cgroup_v1_combined_mount_and_separate_controllers(tmp_path):
    root = tmp_path / "cg"
    cpu = root / "cpu,cpuacct" / "slurm" / "uid_1"
    memory = root / "memory" / "slurm" / "uid_1"
    cpu.mkdir(parents=True)
    memory.mkdir(parents=True)
    (cpu / "cpu.cfs_quota_us").write_text("600000\n")
    (cpu / "cpu.cfs_period_us").write_text("100000\n")
    (root / "cpu,cpuacct" / "slurm" / "cpu.cfs_quota_us").write_text("300000\n")
    (root / "cpu,cpuacct" / "slurm" / "cpu.cfs_period_us").write_text("100000\n")
    (memory / "memory.limit_in_bytes").write_text(str(16 * resources.GIB))
    (root / "memory" / "slurm" / "memory.limit_in_bytes").write_text("9223372036854771712")
    proc = _proc_cgroup(tmp_path, "5:memory:/slurm/uid_1\n3:cpu,cpuacct:/slurm/uid_1\n")

    assert resources.effective_cpus(root, affinity=range(64), proc=proc) == 3
    assert resources.memory_limit_bytes(root, tmp_path / "none", proc=proc, environ={}) == 16 * resources.GIB


def test_job_cgroup_v1_uses_a_per_controller_mount_name(tmp_path):
    root = tmp_path / "cg"
    cpu = root / "cpu" / "job"
    cpu.mkdir(parents=True)
    (cpu / "cpu.cfs_quota_us").write_text("200000\n")
    (cpu / "cpu.cfs_period_us").write_text("100000\n")
    proc = _proc_cgroup(tmp_path, "3:cpu,cpuacct:/job\n")

    assert resources.effective_cpus(root, affinity=range(64), proc=proc) == 2


def test_cpus_fall_back_to_slurm_when_no_cgroup_limit(tmp_path):
    proc = _proc_cgroup(tmp_path, "0::/job\n")

    def cpus(affinity, **environ):
        return resources.effective_cpus(tmp_path, affinity=range(affinity), proc=proc, environ=environ)

    assert cpus(64, SLURM_CPUS_PER_TASK="16") == 16
    assert cpus(64, SLURM_CPUS_ON_NODE="12") == 12
    assert cpus(4, SLURM_CPUS_ON_NODE="12") == 4
    assert cpus(64, SLURM_CPUS_PER_TASK="x") == 64


def test_memory_falls_back_to_slurm_before_meminfo(tmp_path):
    proc = _proc_cgroup(tmp_path, "0::/job\n")
    info = tmp_path / "meminfo"
    info.write_text("MemAvailable:   1048576 kB\n")

    def limit(environ):
        return resources.memory_limit_bytes(tmp_path, info, proc=proc, environ=environ)

    assert limit({"SLURM_MEM_PER_NODE": "65536"}) == 64 * resources.GIB
    assert limit({"SLURM_MEM_PER_CPU": "4096", "SLURM_CPUS_PER_TASK": "16"}) == 64 * resources.GIB
    assert limit({"SLURM_MEM_PER_CPU": "4096", "SLURM_CPUS_ON_NODE": "8"}) == 32 * resources.GIB
    assert limit({"SLURM_MEM_PER_NODE": "junk"}) == resources.GIB
    assert limit({}) == resources.GIB


def test_cgroup_limit_wins_over_slurm(tmp_path):
    (tmp_path / "memory.max").write_text(str(8 * resources.GIB))
    proc = _proc_cgroup(tmp_path, "0::/\n")

    environ = {"SLURM_MEM_PER_NODE": "65536"}

    limit = resources.memory_limit_bytes(tmp_path, tmp_path / "none", proc=proc, environ=environ)

    assert limit == 8 * resources.GIB
