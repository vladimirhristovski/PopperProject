import json
import math
import os

import pytest

from cluster import resources

pytestmark = pytest.mark.real_probes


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
    base = (resources.VLLM_MEM + resources.JOB_MEM) // resources.GIB
    assert resources.worker_fit(16, 64 * resources.GIB) == 9
    assert resources.worker_fit(16, (base + 2) * resources.GIB) == 2
    assert resources.worker_fit(16, (base + 1) * resources.GIB) == 1
    assert resources.worker_fit(16, base * resources.GIB) == 0
    assert resources.worker_fit(2, 8 * resources.GIB) == min(2 - 7, 8 - base)
    assert resources.required_mem_gib(8) == base + 8
    assert resources.worker_fit(2, 8 * resources.GIB, fake_backend=True) == 1
    assert resources.worker_fit(0, 0, fake_backend=True) == 0
    assert resources.WORKER_MEM == resources.GIB
    assert resources.worker_fit(16, 64 * resources.GIB) >= 8


def test_plan_caps_warns_and_refuses():
    capped = resources.plan_workers(8, cpus=12, mem_bytes=64 * resources.GIB, fake_backend=False)
    assert (capped.workers, capped.refuse) == (5, False) and "5" in capped.message
    refused = resources.plan_workers(8, cpus=2, mem_bytes=8 * resources.GIB, fake_backend=False)
    assert refused.refuse and all(line in refused.message for line in resources.refusal_lines(8))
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


def test_reserve_is_peak_times_1_5_rounded_up_to_gib():
    gib = resources.GIB
    assert resources.reserve(None, 5 * gib) == 5 * gib
    assert resources.reserve(gib, 5 * gib) == 2 * gib
    assert resources.reserve(2 * gib, 5 * gib) == 3 * gib
    assert resources.reserve(601295421, 5 * gib) == gib
    assert resources.reserve(1, 5 * gib) == gib
    assert resources.reserve(math.floor(gib / 1.5), 5 * gib) == gib
    assert resources.reserve(math.floor(gib / 1.5) + 1, 5 * gib) == 2 * gib


def test_measured_file_feeds_the_constants():
    measured = resources.load_measured(resources.MEASURED_FILE)
    assert measured["rule"] == "constant = ceil(peak * 1.5) GiB"
    assert measured["worker_peak_bytes"] == 601295421
    assert resources.SAFETY == 1.5
    assert resources.WORKER_MEM == resources.reserve(measured["worker_peak_bytes"], 0) == resources.GIB
    assert resources.VLLM_MEM == resources.reserve(measured["vllm_peak_bytes"], 16 * resources.GIB)
    assert resources.JOB_MEM == resources.reserve(measured["job_peak_bytes"], 2 * resources.GIB)


def test_load_measured_tolerates_a_missing_or_broken_file(tmp_path):
    assert resources.load_measured(tmp_path / "none.json") == {}
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    assert resources.load_measured(tmp_path / "bad.json") == {}
    (tmp_path / "ok.json").write_text(json.dumps({"worker_peak_bytes": 1}), encoding="utf-8")
    assert resources.load_measured(tmp_path / "ok.json") == {"worker_peak_bytes": 1}


def test_required_mem_derives_from_constants(monkeypatch):
    gib = resources.GIB
    monkeypatch.setattr(resources, "VLLM_MEM", 10 * gib)
    monkeypatch.setattr(resources, "JOB_MEM", 3 * gib)
    monkeypatch.setattr(resources, "WORKER_MEM", 2 * gib)
    assert resources.required_mem_gib(4) == 21
    assert resources.required_mem_gib(4, fake_backend=True) == 11
    monkeypatch.setattr(resources, "WORKER_MEM", gib + 1)
    assert resources.required_mem_gib(1) == 15
    monkeypatch.setattr(resources, "VLLM_CPUS", 5)
    monkeypatch.setattr(resources, "JOB_CPUS", 2)
    monkeypatch.setattr(resources, "WORKER_CPUS", 3)
    assert resources.required_cpus(4) == 19


def test_refusal_lines_show_minimum_and_recommended(monkeypatch):
    gib = resources.GIB
    monkeypatch.setattr(resources, "VLLM_MEM", 10 * gib)
    monkeypatch.setattr(resources, "JOB_MEM", 3 * gib)
    monkeypatch.setattr(resources, "WORKER_MEM", 2 * gib)
    lines = resources.refusal_lines(8)
    half = len(lines) // 2
    minimum, recommended = lines[:half], lines[half:]
    assert "#SBATCH --mem=15G" in minimum
    assert f"#SBATCH --cpus-per-task={resources.required_cpus(1)}" in minimum
    assert "#SBATCH --mem=29G" in recommended
    assert f"#SBATCH --cpus-per-task={resources.required_cpus(8)}" in recommended
    assert "1 worker" in minimum[0] and "8 workers" in recommended[0]
    assert resources.refusal_lines(1) == minimum


def test_render_sbatch_substitutes_memory_and_cpus():
    text = "#SBATCH --cpus-per-task=@CPUS@\n#SBATCH --mem=@MEM@G\n"
    assert resources.render_sbatch(text, workers=3) == (
        f"#SBATCH --cpus-per-task={resources.required_cpus(3)}\n#SBATCH --mem={resources.required_mem_gib(3)}G\n"
    )
    default = resources.render_sbatch(text)
    assert f"--mem={resources.required_mem_gib(resources.DEFAULT_WORKERS)}G" in default


def _v2_job(tmp_path):
    root = tmp_path / "cg"
    job = root / "job_1"
    leaf = job / "step_0"
    leaf.mkdir(parents=True)
    return root, job, leaf, _proc_cgroup(tmp_path, "0::/job_1/step_0\n")


def test_memory_state_v2_reads_the_binding_ancestor_not_the_leaf(tmp_path):
    gib = resources.GIB
    root, job, leaf, proc = _v2_job(tmp_path)
    (job / "memory.max").write_text(str(32 * gib))
    (job / "memory.current").write_text(str(20 * gib))
    (job / "memory.stat").write_text(f"anon 1\ninactive_file {4 * gib}\nactive_file 7\n")
    (leaf / "memory.max").write_text("max")
    (leaf / "memory.current").write_text(str(5 * gib))
    (leaf / "memory.stat").write_text(f"inactive_file {gib}\n")

    state = resources.memory_state(root, proc)

    assert state == resources.MemoryState(limit=32 * gib, working_set=16 * gib, directory=job)


def test_memory_state_v2_prefers_the_smaller_limit_even_when_the_leaf_is_looser(tmp_path):
    gib = resources.GIB
    root, job, leaf, proc = _v2_job(tmp_path)
    (job / "memory.max").write_text(str(32 * gib))
    (job / "memory.current").write_text(str(10 * gib))
    (leaf / "memory.max").write_text(str(48 * gib))
    (leaf / "memory.current").write_text(str(gib))

    state = resources.memory_state(root, proc)

    assert state.limit == 32 * gib and state.directory == job and state.working_set == 10 * gib


def test_memory_state_v1_subtracts_total_inactive_file(tmp_path):
    gib = resources.GIB
    root = tmp_path / "cg"
    memory = root / "memory" / "slurm" / "uid_1"
    memory.mkdir(parents=True)
    (memory / "memory.limit_in_bytes").write_text(str(16 * gib))
    (memory / "memory.usage_in_bytes").write_text(str(9 * gib))
    (memory / "memory.stat").write_text(f"cache 5\ninactive_file 1\ntotal_inactive_file {2 * gib}\n")
    (root / "memory" / "slurm" / "memory.limit_in_bytes").write_text("9223372036854771712")
    proc = _proc_cgroup(tmp_path, "5:memory:/slurm/uid_1\n")

    state = resources.memory_state(root, proc)

    assert state == resources.MemoryState(limit=16 * gib, working_set=7 * gib, directory=memory)


def test_memory_state_is_none_without_a_limit_anywhere(tmp_path):
    root, job, leaf, proc = _v2_job(tmp_path)
    (job / "memory.max").write_text("max")
    (job / "memory.current").write_text("5")

    assert resources.memory_state(root, proc) is None
    assert resources.memory_state(tmp_path / "none", tmp_path / "nothing") is None


def _pressure(some, full=1.0):
    return (
        f"some avg10={some:.2f} avg60=0.00 avg300=0.00 total=1\nfull avg10={full:.2f} avg60=0.00 avg300=0.00 total=1\n"
    )


def test_pressure_reads_only_the_binding_cgroup_and_never_the_host(tmp_path):
    root, job, leaf, proc = _v2_job(tmp_path)
    (job / "memory.max").write_text(str(resources.GIB))
    (leaf / "memory.pressure").write_text(_pressure(77.0))
    (job / "memory.pressure").write_text(_pressure(3.25))
    (proc / "pressure").mkdir()
    (proc / "pressure" / "memory").write_text(_pressure(20.0))

    assert resources.memory_pressure_avg10(root, proc) == 3.25
    (job / "memory.pressure").unlink()
    assert resources.memory_pressure_avg10(root, proc) is None


def test_pressure_without_any_limit_ignores_host_pressure(tmp_path):
    proc = _proc_cgroup(tmp_path, "0::/job\n")
    (proc / "pressure").mkdir()
    (proc / "pressure" / "memory").write_text(_pressure(6.5))

    assert resources.memory_pressure_avg10(tmp_path / "cg", proc) is None


def test_memory_breakdown_reads_anon_and_file_pages_in_v2_and_v1_names(tmp_path):
    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "memory.stat").write_text(
        f"anon {3 * resources.GIB}\nactive_file {2 * resources.GIB}\ninactive_file 5\nfile 9\n"
    )
    v1 = tmp_path / "v1"
    v1.mkdir()
    (v1 / "memory.stat").write_text(
        f"total_rss {4 * resources.GIB}\ntotal_active_file {resources.GIB}\ntotal_inactive_file {6 * resources.GIB}\n"
    )

    assert resources.memory_breakdown(v2) == {
        "anon": 3 * resources.GIB,
        "active_file": 2 * resources.GIB,
        "inactive_file": 5,
    }
    assert resources.memory_breakdown(v1) == {
        "anon": 4 * resources.GIB,
        "active_file": resources.GIB,
        "inactive_file": 6 * resources.GIB,
    }
    assert resources.memory_breakdown(tmp_path / "missing") == {"anon": 0, "active_file": 0, "inactive_file": 0}


@pytest.mark.skipif(not os.environ.get("POPPER_REQUIRE_MEASURED"), reason="release gate, set POPPER_REQUIRE_MEASURED=1")
def test_measurements_are_final():
    measured = resources.load_measured(resources.MEASURED_FILE)
    missing = [key for key in ("vllm_peak_bytes", "job_peak_bytes", "worker_peak_bytes") if not measured.get(key)]
    assert not missing, missing


def test_cgroup_root_override_feeds_the_memory_gate_readers(tmp_path, monkeypatch):
    root = tmp_path / "fake"
    root.mkdir()
    (root / "memory.max").write_text(str(resources.GIB))
    (root / "memory.current").write_text(str(int(0.9 * resources.GIB)))
    (root / "memory.pressure").write_text(_pressure(4.5))
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    monkeypatch.setenv("POPPER_CGROUP_ROOT", str(root))

    state = resources.memory_state()

    assert state.limit == resources.GIB and state.working_set == int(0.9 * resources.GIB)
    assert resources.memory_pressure_avg10() == 4.5


def test_cgroup_root_override_is_ignored_for_the_other_readers(tmp_path, monkeypatch):
    root = tmp_path / "fake"
    root.mkdir()
    (root / "memory.max").write_text("1")
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    monkeypatch.setenv("POPPER_CGROUP_ROOT", str(root))
    proc = tmp_path / "proc"

    assert resources.memory_limit_bytes(tmp_path / "other", tmp_path / "meminfo", proc, environ={}) != 1


def test_cgroup_root_override_is_honoured_only_with_the_fake_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("POPPER_CGROUP_ROOT", str(tmp_path / "fake"))
    monkeypatch.delenv("POPPER_FAKE_BACKEND", raising=False)
    assert resources._gate_root(None) == resources.DEFAULT_CGROUP_ROOT

    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    assert resources._gate_root(None) == str(tmp_path / "fake")
    assert resources._gate_root("explicit") == "explicit"
