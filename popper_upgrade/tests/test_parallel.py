import errno
import hashlib
import json
import shutil
import signal
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cluster import parallel, store, worker
from cluster.dispatch import part_id
from cluster.memgate import MemoryGate
from cluster.resourcelog import RESOURCE_LOG, ResourceLog, process_table

KEY = ("m", "baseline", "gender_bias", "hypothesis one", 0, False)
OTHER_KEY = ("m", "baseline", "gender_bias", "hypothesis two", 1, True)
JOB = {"dir": "jobs/demo", "spec": "spec.json", "name": "demo"}
MODEL = {"name": "m", "port": 8002}


def _row(run_id, status, **extra):
    return {"id": run_id, "status": status, "experiment_id": "e1", **extra}


def _directory(path, rows, trajectories=()):
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps({"snapshot_id": "s1"}), encoding="utf-8")
    store.write_lines(path / "runs.jsonl", rows)
    for run_id in trajectories:
        (path / "trajectories").mkdir(exist_ok=True)
        (path / "trajectories" / f"{run_id}.json").write_text("{}", encoding="utf-8")
    return path


def _statuses(bundle):
    return {run_id: row["status"] for run_id, row in store.merged_runs(bundle).items()}


def test_merge_part_unions_and_relocates_trajectories(tmp_path):
    bundle = _directory(tmp_path / "bundle", [_row("r0", "completed")])
    part = _directory(
        tmp_path / "part",
        [_row("r1", "completed", trajectory_path=str(tmp_path / "part" / "trajectories" / "r1.json"))],
        trajectories=["r1"],
    )

    parallel.merge_part(bundle, part)

    rows = {row["id"]: row for row in store.read_lines(bundle / "runs.jsonl")}
    assert set(rows) == {"r0", "r1"}
    assert Path(rows["r1"]["trajectory_path"]).parent == bundle / "trajectories"
    assert (bundle / "trajectories" / "r1.json").is_file()
    parallel.merge_part(bundle, part)
    assert len({row["id"] for row in store.read_lines(bundle / "runs.jsonl")}) == 2
    assert not [path for path in bundle.iterdir() if path.name.startswith(".")]


def test_merge_part_returns_the_completed_count_and_works_on_an_empty_bundle(tmp_path):
    part = _directory(tmp_path / "part", [_row("r1", "completed"), _row("r2", "running")])

    assert parallel.merge_part(tmp_path / "fresh", part) == 1

    assert _statuses(tmp_path / "fresh") == {"r1": "completed", "r2": "running"}
    assert (tmp_path / "fresh" / "manifest.json").is_file()


def test_merge_part_completed_wins_over_running(tmp_path):
    bundle = _directory(tmp_path / "bundle", [_row("a", "completed"), _row("b", "running")])
    part = _directory(tmp_path / "part", [_row("a", "running"), _row("b", "completed")])

    parallel.merge_part(bundle, part)

    assert _statuses(bundle) == {"a": "completed", "b": "completed"}


def test_archive_part_round_trips_through_merge_part(tmp_path):
    row = _row("r1", "completed", trajectory_path=str(tmp_path / "pid1" / "trajectories" / "r1.json"))
    part = _directory(tmp_path / "pid1", [row], trajectories=["r1"])
    archive = parallel.archive_part(part, tmp_path / "out" / "pid1.tar.gz")

    assert archive == tmp_path / "out" / "pid1.tar.gz"
    assert not list((tmp_path / "out").glob("*.tmp"))
    bundle = tmp_path / "bundle"
    parallel.merge_part(bundle, archive)
    assert _statuses(bundle) == {"r1": "completed"}
    assert (bundle / "trajectories" / "r1.json").is_file()


def test_mark_runs_error_appends_error_rows(tmp_path):
    bundle = _directory(tmp_path / "bundle", [_row("r0", "running"), _row("r1", "running")])

    assert store.mark_runs_error(bundle, ["r0"], "boom") == 1

    rows = store.merged_runs(bundle)
    assert (rows["r0"]["status"], rows["r0"]["error"]) == ("error", "boom")
    assert rows["r1"]["status"] == "running"
    assert store.mark_runs_error(bundle, [], "boom") == 0


class FakeHf:
    def __init__(self, tmp_path, reachable=True, enabled=True, learn_source=None, parts=()):
        self.namespace = "ns"
        self.enabled = enabled
        self.is_reachable = reachable
        self.learn_source = learn_source
        self.parts = list(parts)
        self.calls = []
        self.enqueued = []
        self.tmp_path = tmp_path

    def reachable(self):
        self.calls.append("reachable")
        return self.is_reachable

    def pull_learn(self, dest):
        self.calls.append("pull_learn")
        if self.learn_source is None:
            return None
        return parallel.learn_archive(self.learn_source, Path(dest) / "ns" / "learn.tar.gz")

    def pull_missing(self, have, dest):
        self.calls.append(("pull_missing", set(have)))
        pulled = []
        for name, directory in self.parts:
            if name not in have:
                pulled.append(parallel.archive_part(directory, Path(dest) / "ns" / "parts" / f"{name}.tar.gz"))
        return pulled

    def enqueue(self, kind, name, path):
        self.enqueued.append((kind, name, Path(path)))

    def enqueue_backlog(self, directory):
        self.calls.append(("backlog", Path(directory)))


def _learn_source(tmp_path):
    source = _directory(tmp_path / "source", [_row("learn1", "completed")])
    (source / "freeze.json").write_text(json.dumps({"snapshot_id": "frozen"}), encoding="utf-8")
    (source / "frozen_snapshot.json").write_text("{}", encoding="utf-8")
    (source / "candidate_skills.jsonl").write_text('{"id": "c1"}\n', encoding="utf-8")
    store.write_lines(source / "experiments.jsonl", [{"id": "e1", "spec": {}}])
    return source


def test_learn_archive_carries_the_learn_files_only(tmp_path):
    source = _learn_source(tmp_path)
    (source / "extra.txt").write_text("x", encoding="utf-8")

    archive = parallel.learn_archive(source, tmp_path / "learn.tar.gz")

    with tarfile.open(archive) as tar:
        names = set(tar.getnames())
    assert {"runs.jsonl", "freeze.json", "frozen_snapshot.json", "candidate_skills.jsonl", "manifest.json"} <= names
    assert "extra.txt" not in names


def test_restore_pulls_learn_only_without_local_freeze_and_merges_parts(tmp_path):
    source = _learn_source(tmp_path)
    part_a = _directory(tmp_path / "pa", [_row("ra", "completed")])
    part_b = _directory(tmp_path / "pb", [_row("rb", "completed")])
    bundle = tmp_path / "bundle"
    (bundle / "parts").mkdir(parents=True)
    parallel.archive_part(_directory(tmp_path / "pa2", [_row("rz", "completed")]), bundle / "parts" / "pa.tar.gz")
    hf = FakeHf(tmp_path, learn_source=source, parts=[("pa", part_a), ("pb", part_b)])

    merged = parallel.restore(bundle, hf)

    assert hf.calls[:2] == ["reachable", "pull_learn"]
    assert ("pull_missing", {"pa"}) in hf.calls
    assert (bundle / "freeze.json").is_file()
    assert set(_statuses(bundle)) == {"learn1", "rb"}
    assert merged == 1
    assert hf.calls[-1] == ("backlog", bundle / "parts")

    again = FakeHf(tmp_path, learn_source=source)
    parallel.restore(bundle, again)

    assert "pull_learn" not in again.calls


def test_restore_continues_when_unreachable_or_disabled(tmp_path):
    bundle = tmp_path / "bundle"
    down = FakeHf(tmp_path, reachable=False)

    assert parallel.restore(bundle, down) == 0
    assert down.calls == ["reachable", ("backlog", bundle / "parts")]

    off = FakeHf(tmp_path, enabled=False)
    assert parallel.restore(bundle, off) == 0
    assert off.calls == [("backlog", bundle / "parts")]


def test_restore_survives_a_corrupt_remote_part(tmp_path):
    bundle = tmp_path / "bundle"
    good = _directory(tmp_path / "good", [_row("rg", "completed")])
    hf = FakeHf(tmp_path, learn_source=_learn_source(tmp_path), parts=[("good", good)])
    original = hf.pull_missing

    def pull(have, dest):
        broken = Path(dest) / "ns" / "parts" / "broken.tar.gz"
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_bytes(b"not a tar")
        return [broken, *original(have, dest)]

    hf.pull_missing = pull

    assert parallel.restore(bundle, hf) == 1
    assert _statuses(bundle) == {"learn1": "completed", "rg": "completed"}


def test_restore_pulls_no_parts_without_a_local_or_restored_freeze(tmp_path):
    bundle = tmp_path / "bundle"
    part = _directory(tmp_path / "pa", [_row("ra", "completed")])
    hf = FakeHf(tmp_path, parts=[("pa", part)])

    assert parallel.restore(bundle, hf) == 0

    assert hf.calls == ["reachable", "pull_learn", ("backlog", bundle / "parts")]
    assert not bundle.exists() or store.merged_runs(bundle) == {}


def test_restore_pulls_parts_with_a_local_freeze_without_fetching_learn(tmp_path):
    source = _learn_source(tmp_path)
    bundle = tmp_path / "bundle"
    shutil.copytree(source, bundle)
    part = _directory(tmp_path / "pa", [_row("ra", "completed")])
    hf = FakeHf(tmp_path, parts=[("pa", part)])

    assert parallel.restore(bundle, hf) == 1

    assert "pull_learn" not in hf.calls
    assert _statuses(bundle) == {"learn1": "completed", "ra": "completed"}


def test_restore_merges_only_rows_of_experiments_known_to_the_bundle(tmp_path, capsys):
    source = _learn_source(tmp_path)
    foreign = [_row("rf", "completed", experiment_id="old"), _row("rk", "completed")]
    part = _directory(tmp_path / "pa", foreign, trajectories=["rf", "rk"])
    store.write_lines(part / "experiments.jsonl", [{"id": "old", "spec": {}}, {"id": "e1", "spec": {}}])
    store.write_lines(part / "run_skills.jsonl", [{"run_id": "rf", "skill_id": "s", "role": "r"}])
    bundle = tmp_path / "bundle"
    hf = FakeHf(tmp_path, learn_source=source, parts=[("pa", part)])

    assert parallel.restore(bundle, hf) == 1

    assert _statuses(bundle) == {"learn1": "completed", "rk": "completed"}
    assert [row["id"] for row in store.read_lines(bundle / "experiments.jsonl")] == ["e1"]
    assert store.read_lines(bundle / "run_skills.jsonl") == []
    assert not (bundle / "trajectories" / "rf.json").exists()
    assert "skipped 1 rows" in capsys.readouterr().err


def test_restore_warns_loudly_when_unreachable_without_a_freeze(tmp_path, capsys):
    bundle = tmp_path / "bundle"

    parallel.restore(bundle, FakeHf(tmp_path, reachable=False))

    err = capsys.readouterr().err
    assert "WARNING" in err and "redone" in err

    shutil.copytree(_learn_source(tmp_path), bundle)
    parallel.restore(bundle, FakeHf(tmp_path, reachable=False))

    assert "WARNING" not in capsys.readouterr().err


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Child:
    def __init__(self, clock, exit_at, pid, code=0):
        self.clock = clock
        self.exit_at = exit_at
        self.pid = pid
        self.code = code
        self.returncode = None

    def poll(self):
        if self.returncode is None and self.clock() >= self.exit_at:
            self.returncode = self.code
        return self.returncode


class Rig:
    def __init__(self, tmp_path, outcome="completed", duration=5, workers=2, code=0, log_text=""):
        self.clock = Clock()
        self.code = code
        self.log_text = log_text
        self.bundle = tmp_path / "bundle"
        self.outcome = outcome
        self.duration = duration
        self.workers = workers
        self.commands = []
        self.kills = []
        self.leftovers = []
        self.children = {}
        self.hf = SimpleNamespace(enqueue=lambda *args: self.enqueued.append(args))
        self.enqueued = []
        self.options = {
            "popen": self.popen,
            "clock": self.clock,
            "sleep": self.clock.sleep,
            "kill_group": self.kill,
            "gate": None,
        }

    def popen(self, command, **kwargs):
        self.commands.append(command)
        part_dir = Path(command[command.index("--part-dir") + 1])
        self.leftovers.append((part_dir / "junk").exists())
        run_id = f"run-{len(self.commands)}"
        if self.log_text:
            Path(command[command.index("--log") + 1]).write_text(self.log_text, encoding="utf-8")
        if self.outcome is not None:
            row = _row(run_id, self.outcome, trajectory_path=str(part_dir / "trajectories" / f"{run_id}.json"))
            _directory(part_dir, [row], trajectories=[run_id])
        child = Child(self.clock, self.clock() + self.duration, 5000 + len(self.commands), self.code)
        self.children[child.pid] = child
        return child

    def kill(self, pid, sig):
        self.kills.append((pid, sig))
        self.children[pid].returncode = -int(sig)

    def build(self, **kwargs):
        return parallel.build_parallel(
            {**JOB, "dir": "jobs/demo"},
            self.bundle,
            self.bundle.parent,
            self.workers,
            self.hf,
            self.bundle / "frozen_snapshot.json",
            MODEL,
            8003,
            dispatcher_options=self.options,
            **kwargs,
        )

    def run(self, run, keys, stop_requested=None):
        return run(keys, lambda key: True, stop_requested, lambda: True)


def test_worker_command_passes_the_parent_overrides(tmp_path):
    rig = Rig(tmp_path)

    rig.run(rig.build(replicates=3, per_task=2, tasks=["gender_bias", "other"]), [KEY])

    command = rig.commands[0]
    pairs = dict(zip(command[3::2], command[4::2], strict=True))
    assert command[1:3] == ["-m", "cluster.worker"]
    assert json.loads(pairs["--run-key"]) == list(KEY)
    assert pairs["--spec"] == str((Path("jobs/demo") / "spec.json").resolve())
    assert pairs["--model"] == "m"
    assert pairs["--library"] == str(rig.bundle / "frozen_snapshot.json")
    assert pairs["--upstream-port"] == "8003"
    assert pairs["--environment"] == "cluster"
    assert pairs["--part-dir"] == str(rig.bundle / "parts" / part_id(KEY))
    assert pairs["--log"] == str(rig.bundle / "parts" / f"{part_id(KEY)}.log")
    assert (pairs["--replicates"], pairs["--examples-per-task"], pairs["--tasks"]) == ("3", "2", "gender_bias,other")
    parsed = worker.parse_args(command[3:])
    assert tuple(parsed.run_key) == KEY
    assert (parsed.replicates, parsed.examples_per_task, parsed.tasks) == (3, 2, "gender_bias,other")


def test_worker_command_omits_unset_overrides(tmp_path):
    rig = Rig(tmp_path)

    rig.run(rig.build(), [KEY])

    assert not {"--replicates", "--examples-per-task", "--tasks"} & set(rig.commands[0])


def test_finished_completed_run_is_merged_archived_and_queued(tmp_path):
    rig = Rig(tmp_path)

    result = rig.run(rig.build(), [KEY, OTHER_KEY])

    assert result["finished"] == 2
    assert _statuses(rig.bundle) == {"run-1": "completed", "run-2": "completed"}
    assert (rig.bundle / "trajectories" / "run-1.json").is_file()
    tar = rig.bundle / "parts" / f"{part_id(KEY)}.tar.gz"
    assert ("parts", part_id(KEY), tar) in rig.enqueued
    assert tar.is_file()
    assert not (rig.bundle / "parts" / part_id(KEY)).exists()
    assert (rig.bundle / "parts" / f"{part_id(KEY)}.log").parent.is_dir()


def test_unreadable_part_is_skipped_and_not_queued(tmp_path, capsys):
    rig = Rig(tmp_path)
    original = rig.popen

    def corrupting(command, **kwargs):
        child = original(command, **kwargs)
        part_dir = Path(command[command.index("--part-dir") + 1])
        (part_dir / "runs.jsonl").write_text("{broken\n{}\n", encoding="utf-8")
        return child

    rig.options["popen"] = corrupting

    result = rig.run(rig.build(), [KEY])

    assert result["finished"] == 1
    assert rig.enqueued == []
    assert store.merged_runs(rig.bundle) == {}
    assert not (rig.bundle / "parts" / f"{part_id(KEY)}.tar.gz").exists()
    assert "could not be merged" in capsys.readouterr().err


def test_a_part_with_a_half_written_last_row_keeps_its_earlier_rows(tmp_path):
    rig = Rig(tmp_path, outcome="running")
    original = rig.popen

    def truncating(command, **kwargs):
        child = original(command, **kwargs)
        part_dir = Path(command[command.index("--part-dir") + 1])
        with (part_dir / "runs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"id": "run-1", "status": "compl')
        return child

    rig.options["popen"] = truncating

    rig.run(rig.build(), [KEY])

    assert store.merged_runs(rig.bundle)["run-1"]["status"] == "error"


def test_failed_run_is_merged_as_error_and_not_queued(tmp_path):
    rig = Rig(tmp_path, outcome="running")

    rig.run(rig.build(), [KEY])

    row = store.merged_runs(rig.bundle)["run-1"]
    assert row["status"] == "error"
    assert rig.enqueued == []
    assert not (rig.bundle / "parts" / f"{part_id(KEY)}.tar.gz").exists()


def test_watchdog_kills_group_and_marks_error(tmp_path, monkeypatch):
    monkeypatch.setenv(parallel.RUN_TIMEOUT_ENV, "0.001")
    rig = Rig(tmp_path, outcome="running", duration=10**9, workers=1)

    result = rig.run(rig.build(), [KEY])

    assert result["timed_out"] == [KEY]
    assert rig.kills[0] == (5001, signal.SIGTERM)
    row = store.merged_runs(rig.bundle)["run-1"]
    assert row["status"] == "error"
    assert "wall-time cap" in row["error"]
    assert rig.enqueued == []


def test_timed_out_run_is_retried_on_next_submission(tmp_path, monkeypatch):
    monkeypatch.setenv(parallel.RUN_TIMEOUT_ENV, "0.001")
    rig = Rig(tmp_path, outcome="running", duration=10**9, workers=1)
    rig.run(rig.build(), [KEY])
    assert store.close_stale_runs(rig.bundle) == 0
    stale = rig.bundle / "parts" / part_id(KEY)
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "junk").write_text("x", encoding="utf-8")
    monkeypatch.delenv(parallel.RUN_TIMEOUT_ENV)
    rig.outcome, rig.duration = "completed", 5

    rig.run(rig.build(), [KEY])

    assert len(rig.commands) == 2
    assert rig.leftovers == [False, False]
    assert _statuses(rig.bundle) == {"run-1": "error", "run-2": "completed"}
    assert len(rig.enqueued) == 1


def test_stopped_children_end_as_error_rows_for_retry(tmp_path):
    rig = Rig(tmp_path, outcome="running", duration=10**9, workers=1)

    result = rig.run(rig.build(), [KEY, OTHER_KEY], stop_requested=lambda: rig.clock.now > 0)

    assert result["stale"] == [KEY]
    row = store.merged_runs(rig.bundle)["run-1"]
    assert row["status"] == "error"
    assert "stopped" in row["error"]
    assert not (rig.bundle / "parts" / part_id(KEY)).exists()
    assert rig.enqueued == []


def test_leftover_parts_of_unfinished_keys_are_removed_before_dispatch(tmp_path):
    rig = Rig(tmp_path)
    parts = rig.bundle / "parts"
    for name in (part_id(KEY), part_id(OTHER_KEY)):
        (parts / name).mkdir(parents=True)
        (parts / name / "junk").write_text("x", encoding="utf-8")
        (parts / f"{name}.log").write_text("old", encoding="utf-8")
    kept = parts / "abc.tar.gz"
    kept.write_bytes(b"x")

    rig.run(rig.build(), [KEY])

    assert rig.leftovers == [False]
    assert (parts / part_id(OTHER_KEY) / "junk").exists()
    assert kept.exists()
    assert "old" not in (parts / f"{part_id(KEY)}.log").read_text(encoding="utf-8")


def test_existing_part_dir_of_a_pending_key_is_settled_before_it_is_discarded(tmp_path):
    rig = Rig(tmp_path, outcome="running", duration=10**9, workers=1)
    leftover = rig.bundle / "parts" / part_id(KEY)
    _directory(leftover, [_row("old-c", "completed"), _row("old-r", "running")])

    rig.run(rig.build(), [KEY], stop_requested=lambda: rig.clock.now > 0)

    rows = store.merged_runs(rig.bundle)
    assert (rows["old-c"]["status"], rows["old-r"]["status"]) == ("completed", "error")
    assert rows["old-r"]["error"] == store.STALE_MESSAGE
    tar = rig.bundle / "parts" / f"{part_id(KEY)}.tar.gz"
    assert ("parts", part_id(KEY), tar) in rig.enqueued
    assert tar.is_file()
    assert rig.leftovers == [False]


def test_recover_merges_and_queues_leftover_parts_without_starting_a_worker(tmp_path):
    rig = Rig(tmp_path)
    leftover = rig.bundle / "parts" / part_id(KEY)
    _directory(leftover, [_row("old-c", "completed")])

    rig.build().recover([KEY, OTHER_KEY])

    assert _statuses(rig.bundle) == {"old-c": "completed"}
    tar = rig.bundle / "parts" / f"{part_id(KEY)}.tar.gz"
    assert set(rig.enqueued) == {("parts", part_id(KEY), tar)}
    assert not leftover.exists()
    assert rig.commands == []


def test_existing_completed_part_tar_of_a_pending_key_is_kept_and_queued(tmp_path):
    rig = Rig(tmp_path, outcome="running")
    parts = rig.bundle / "parts"
    parts.mkdir(parents=True)
    tar = parts / f"{part_id(KEY)}.tar.gz"
    tar.write_bytes(b"x")

    rig.run(rig.build(), [KEY])

    assert tar.read_bytes() == b"x"
    assert ("parts", part_id(KEY), tar) in rig.enqueued


def test_worker_exit_without_a_run_row_writes_an_error_row_with_the_log_tail(tmp_path):
    rig = Rig(tmp_path, outcome=None, code=3, log_text="x" * 5000 + "boom-end")
    _directory(rig.bundle, [])
    store.write_lines(
        rig.bundle / "experiments.jsonl",
        [{"id": "learn", "spec": {"phase": "learn"}}, {"id": "e2", "spec": {"phase": "evaluate"}}],
    )

    rig.run(rig.build(), [KEY])

    (row,) = store.final_runs(rig.bundle)
    assert row["status"] == "error"
    assert row["error"].startswith("the worker exited with code 3 before recording a run; log tail: ")
    assert row["error"].endswith("boom-end") and len(row["error"]) < 2300
    assert (row["model_name"], row["arm"], row["task"], row["hypothesis"], row["replicate"], row["permuted"]) == KEY
    assert row["experiment_id"] == "e2"
    assert rig.enqueued == []


def test_worker_exit_without_a_run_row_and_without_a_log_still_leaves_an_error_row(tmp_path):
    rig = Rig(tmp_path, outcome=None, code=1)

    rig.run(rig.build(), [KEY])

    (row,) = store.final_runs(rig.bundle)
    assert row["status"] == "error" and "exited with code 1" in row["error"]


def _cgroup(tmp_path):
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "memory.current").write_text("1000\n", encoding="utf-8")
    (root / "memory.peak").write_text("2000\n", encoding="utf-8")
    (root / "cpu.stat").write_text("usage_usec 777\nuser_usec 5\n", encoding="utf-8")
    return root


UID = 1000


def _process(proc, pid, command, pgrp, rss_kb, uid=UID):
    path = proc / str(pid)
    path.mkdir(parents=True)
    (path / "cmdline").write_bytes("\0".join(command).encode() + b"\0")
    (path / "stat").write_text(f"{pid} ({command[0]}) S 1 {pgrp} {pgrp} 0 -1", encoding="utf-8")
    status = f"Name:\t{command[0]}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nVmRSS:\t{rss_kb} kB\n"
    (path / "status").write_text(status, encoding="utf-8")


def test_resource_log_sample_reads_cgroup_and_proc(tmp_path):
    proc = tmp_path / "proc"
    _process(proc, 100, ["python", "-m", "vllm.entrypoints.openai.api_server"], 100, 1000)
    _process(proc, 101, ["VLLM::EngineCore"], 100, 4000)
    _process(proc, 200, ["python", "-m", "cluster.worker", "--spec", "x"], 200, 2048)
    _process(proc, 201, ["python", "-m", "cluster.worker", "--spec", "y"], 201, 1024)
    _process(proc, 300, ["bash"], 300, 9999)
    log = ResourceLog(tmp_path, root=_cgroup(tmp_path), proc=proc, clock=lambda: 42.0, uid=UID)

    sample = log.sample()

    assert sample == {
        "ts": 42.0,
        "cgroup_memory_current": 1000,
        "cgroup_memory_peak": 2000,
        "cgroup_cpu_usage_usec": 777,
        "vllm_rss_bytes": 5000 * 1024,
        "worker_rss_bytes": 3072 * 1024,
        "workers_running": 2,
    }


def test_process_table_lists_processes_with_group_rss_and_uid_filter(tmp_path):
    proc = tmp_path / "proc"
    _process(proc, 200, ["python", "-m", "cluster.worker"], 200, 2048)
    _process(proc, 201, ["child"], 200, 1024)
    _process(proc, 300, ["other"], 300, 5, uid=0)
    (proc / "self").mkdir()

    mine = process_table(proc, UID)

    table = sorted((pid, group, rss) for pid, group, _, rss, _ in mine)
    assert table == [(200, 200, 2048 * 1024), (201, 200, 1024 * 1024)]
    assert {row[0] for row in process_table(proc, None)} == {200, 201, 300}
    assert process_table(tmp_path / "nothing", UID) is None


def test_build_parallel_gates_with_a_memory_gate_unless_options_supply_one(tmp_path, monkeypatch):
    seen = []

    class Spy:
        def __init__(self, *args, **kwargs):
            seen.append(kwargs.get("gate", "default"))

        def run(self, *args):
            return {}

    monkeypatch.setattr(parallel, "Dispatcher", Spy)
    rig = Rig(tmp_path)
    rig.run(rig.build(), [])
    rig.options.pop("gate")
    rig.run(rig.build(), [])
    sentinel = object()
    rig.options["gate"] = sentinel
    rig.run(rig.build(), [])

    assert seen[0] is None and isinstance(seen[1], MemoryGate) and seen[2] is sentinel


def test_resource_log_sample_uses_the_given_vllm_pid_and_worker_counter(tmp_path):
    proc = tmp_path / "proc"
    _process(proc, 55, ["server"], 55, 10)
    _process(proc, 56, ["child"], 55, 20)
    log = ResourceLog(tmp_path, root=tmp_path / "none", proc=proc, vllm_pid=55, workers=lambda: 7, uid=UID)

    sample = log.sample()

    assert sample["vllm_rss_bytes"] == 30 * 1024
    assert sample["workers_running"] == 7


def test_resource_log_counts_only_processes_of_the_current_uid(tmp_path):
    proc = tmp_path / "proc"
    _process(proc, 100, ["python", "-m", "vllm.entrypoints.openai.api_server"], 100, 1000)
    _process(proc, 101, ["VLLM::EngineCore"], 100, 4000, uid=0)
    _process(proc, 200, ["python", "-m", "cluster.worker", "--spec", "x"], 200, 2048)
    _process(proc, 201, ["python", "-m", "cluster.worker", "--spec", "y"], 201, 1024, uid=2000)
    _process(proc, 202, ["python", "-m", "cluster.worker", "--spec", "z"], 202, 512, uid=0)
    log = ResourceLog(tmp_path, root=tmp_path / "none", proc=proc, uid=UID)

    sample = log.sample()

    assert sample["vllm_rss_bytes"] == 1000 * 1024
    assert sample["worker_rss_bytes"] == 2048 * 1024
    assert sample["workers_running"] == 1


def test_resource_log_reads_the_job_cgroup_v2(tmp_path):
    root = tmp_path / "cg"
    job = root / "job_9"
    job.mkdir(parents=True)
    (root / "memory.current").write_text("1\n", encoding="utf-8")
    (job / "memory.current").write_text("1000\n", encoding="utf-8")
    (job / "memory.peak").write_text("2000\n", encoding="utf-8")
    (job / "cpu.stat").write_text("usage_usec 777\n", encoding="utf-8")
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/job_9\n", encoding="utf-8")

    sample = ResourceLog(tmp_path, root=root, proc=proc, uid=UID).sample()

    assert sample["cgroup_memory_current"] == 1000
    assert sample["cgroup_memory_peak"] == 2000
    assert sample["cgroup_cpu_usage_usec"] == 777


def test_resource_log_reads_the_job_cgroup_v1(tmp_path):
    root = tmp_path / "cg"
    memory = root / "memory" / "slurm" / "job_9"
    cpuacct = root / "cpu,cpuacct" / "slurm" / "job_9"
    memory.mkdir(parents=True)
    cpuacct.mkdir(parents=True)
    (memory / "memory.usage_in_bytes").write_text("1000\n", encoding="utf-8")
    (memory / "memory.max_usage_in_bytes").write_text("2000\n", encoding="utf-8")
    (cpuacct / "cpuacct.usage").write_text("777000\n", encoding="utf-8")
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("4:memory:/slurm/job_9\n2:cpu,cpuacct:/slurm/job_9\n", encoding="utf-8")

    sample = ResourceLog(tmp_path, root=root, proc=proc, uid=UID).sample()

    assert sample["cgroup_memory_current"] == 1000
    assert sample["cgroup_memory_peak"] == 2000
    assert sample["cgroup_cpu_usage_usec"] == 777


def test_resource_log_missing_files_are_none(tmp_path):
    log = ResourceLog(tmp_path, root=tmp_path / "none", proc=tmp_path / "nothing", clock=lambda: 1.0)

    assert log.sample() == {
        "ts": 1.0,
        "cgroup_memory_current": None,
        "cgroup_memory_peak": None,
        "cgroup_cpu_usage_usec": None,
        "vllm_rss_bytes": None,
        "worker_rss_bytes": None,
        "workers_running": None,
    }


def test_resource_log_thread_appends_lines_until_stopped(tmp_path):
    log = ResourceLog(tmp_path, interval=0.01, root=tmp_path / "none", proc=tmp_path / "nothing")

    log.start()
    deadline = time.monotonic() + 10
    path = tmp_path / RESOURCE_LOG
    while time.monotonic() < deadline and (not path.exists() or len(path.read_text(encoding="utf-8").splitlines()) < 3):
        time.sleep(0.01)
    log.stop()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 3 and all("ts" in json.loads(line) for line in lines)
    count = len(lines)
    time.sleep(0.05)
    assert len(path.read_text(encoding="utf-8").splitlines()) == count


def test_worker_command_paths_are_absolute_for_relative_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rig = Rig(tmp_path)
    build = parallel.build_parallel(
        {"dir": "jobs/demo", "spec": "spec.json", "name": "demo"},
        Path("bundle"),
        Path("."),
        2,
        rig.hf,
        Path("lib/frozen.json"),
        MODEL,
        8003,
        dispatcher_options=rig.options,
    )

    build([KEY], lambda key: True, None, lambda: True)

    command = rig.commands[0]
    pairs = dict(zip(command[3::2], command[4::2], strict=True))
    for flag in ("--spec", "--library", "--part-dir", "--log"):
        assert Path(pairs[flag]).is_absolute(), flag


def test_empty_part_dir_before_the_worker_writes_is_a_row_less_exit(tmp_path):
    rig = Rig(tmp_path, outcome=None, code=2)
    original = rig.options["popen"]

    def making_dir(command, **kwargs):
        Path(command[command.index("--part-dir") + 1]).mkdir(parents=True, exist_ok=True)
        return original(command, **kwargs)

    rig.options["popen"] = making_dir

    rig.run(rig.build(), [KEY])

    (row,) = store.final_runs(rig.bundle)
    assert row["status"] == "error" and "exited with code 2 before recording a run" in row["error"]
    assert not (rig.bundle / "parts" / part_id(KEY)).exists()


def _tree_hashes(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_write_archive_failure_removes_the_temp_and_raises_archive_error(tmp_path):
    target = tmp_path / "out" / "result.tar.gz"

    def fill(tar):
        raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(parallel.ArchiveError) as caught:
        parallel.write_archive(target, fill)

    error = caught.value
    assert isinstance(error, OSError)
    assert error.path == target
    assert "No space left on device" in error.reason
    assert error.free_gib >= 0
    assert str(target) in str(error) and "GiB free" in str(error)
    assert not list(target.parent.glob("*.tmp")) and not target.exists()


def test_write_archive_failure_keeps_an_existing_archive(tmp_path):
    target = tmp_path / "result.tar.gz"
    target.write_bytes(b"previous")

    with pytest.raises(parallel.ArchiveError):
        parallel.write_archive(target, lambda tar: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))

    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob("*.tmp"))


def test_merge_part_with_a_full_disk_leaves_the_bundle_byte_identical(tmp_path, monkeypatch):
    bundle = _directory(tmp_path / "bundle", [_row("r0", "completed")], trajectories=["r0"])
    part = _directory(tmp_path / "part", [_row("r1", "completed")], trajectories=["r1"])
    before = _tree_hashes(bundle)
    calls = []

    def full_disk(path, rows):
        calls.append(path)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(store, "write_lines", full_disk)

    with pytest.raises(OSError):
        parallel.merge_part(bundle, part)

    assert calls
    assert _tree_hashes(bundle) == before
    assert not [path for path in bundle.iterdir() if path.name.startswith(".")]


def test_a_worker_that_found_the_server_gone_leaves_an_outage_row_not_an_attempt(tmp_path):
    rig = Rig(tmp_path, outcome=None, code=4, log_text="error: the upstream server is not responding")

    rig.run(rig.build(), [KEY])

    (row,) = store.final_runs(rig.bundle)
    assert row["status"] == "error" and row["error"].startswith(store.OUTAGE_MESSAGE)
    assert "not responding" in row["error"]


def test_running_rows_of_a_worker_that_exited_4_end_as_outage_rows(tmp_path):
    rig = Rig(tmp_path, outcome="running", code=4)

    rig.run(rig.build(), [KEY])

    assert store.merged_runs(rig.bundle)["run-1"]["error"] == store.OUTAGE_MESSAGE


def test_a_failing_worker_is_an_outage_only_when_the_server_no_longer_answers(tmp_path):
    answering = Rig(tmp_path / "up", outcome="running", code=1)
    answering.build()([KEY], lambda key: True, None, lambda: True)
    gone = Rig(tmp_path / "down", outcome="running", code=1)
    gone.build()([KEY], lambda key: True, None, lambda: not gone.commands)

    assert store.merged_runs(answering.bundle)["run-1"]["error"] == "the worker exited with code 1"
    assert store.merged_runs(gone.bundle)["run-1"]["error"] == store.OUTAGE_MESSAGE


def test_the_parts_directory_stays_put_when_the_working_directory_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rig = Rig(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    run = parallel.build_parallel(
        {"dir": "jobs/demo", "spec": "spec.json", "name": "demo"},
        Path("bundle"),
        Path("."),
        1,
        rig.hf,
        Path("lib/frozen.json"),
        MODEL,
        8003,
        dispatcher_options=rig.options,
    )
    monkeypatch.chdir(elsewhere)

    run([KEY], lambda key: True, None, lambda: True)

    assert (tmp_path / "bundle" / "parts" / f"{part_id(KEY)}.tar.gz").is_file()
    assert not (elsewhere / "bundle").exists()
    pairs = dict(zip(rig.commands[0][3::2], rig.commands[0][4::2], strict=True))
    assert pairs["--library"] == str(tmp_path / "lib" / "frozen.json")


def _recording_errors(rig, text, status="error"):
    original = rig.popen

    def popen(command, **kwargs):
        child = original(command, **kwargs)
        part_dir = Path(command[command.index("--part-dir") + 1])
        rows = store.read_lines(part_dir / "runs.jsonl")
        store.write_lines(part_dir / "runs.jsonl", [{**row, "status": status, "error": text} for row in rows])
        return child

    rig.options["popen"] = popen


def _run_with_probe(rig, up):
    rig.build()([KEY], lambda key: True, None, lambda: up or not rig.commands)


FLIGHT_ERROR = "InternalServerError('Error code: 502')"


def test_an_error_the_worker_recorded_while_the_server_is_gone_is_an_outage_with_its_text_kept(tmp_path):
    rig = Rig(tmp_path, outcome="running", code=0)
    _recording_errors(rig, FLIGHT_ERROR)

    _run_with_probe(rig, up=False)

    row = store.merged_runs(rig.bundle)["run-1"]
    assert row["error"] == f"{store.OUTAGE_MESSAGE}: {FLIGHT_ERROR}"
    assert not store.counts_as_attempt(row)


def test_an_error_while_the_server_still_answers_stays_an_attempt(tmp_path):
    rig = Rig(tmp_path, outcome="running", code=0)
    _recording_errors(rig, FLIGHT_ERROR)

    _run_with_probe(rig, up=True)

    row = store.merged_runs(rig.bundle)["run-1"]
    assert row["error"] == FLIGHT_ERROR and store.counts_as_attempt(row)


def test_a_completed_run_is_never_touched_when_the_server_is_gone(tmp_path):
    rig = Rig(tmp_path, outcome="completed", code=0)

    _run_with_probe(rig, up=False)

    assert store.merged_runs(rig.bundle)["run-1"]["status"] == "completed"
    assert len(rig.enqueued) == 1


def test_a_run_that_hit_its_own_time_cap_still_counts_when_the_server_is_gone(tmp_path, monkeypatch):
    monkeypatch.setenv(parallel.RUN_TIMEOUT_ENV, "0.001")
    rig = Rig(tmp_path, outcome="running", duration=10**9, workers=1)

    rig.build()([KEY], lambda key: True, None, lambda: not rig.commands)

    row = store.merged_runs(rig.bundle)["run-1"]
    assert row["error"] == parallel.TIMEOUT_MESSAGE and store.counts_as_attempt(row)
