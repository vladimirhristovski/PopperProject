import json
import os
from pathlib import Path
from types import SimpleNamespace

from cluster import discover
from cluster import job as job_module
from popper_upgrade.tests.fakes import write_job

MODEL = "org/model"
REVISION = "rev1"
SECRET = "hf_SECRET_VALUE_123"


def _snapshot(root, complete=True, model=MODEL, revision=REVISION):
    folder = Path(root) / "hub" / f"models--{model.replace('/', '--')}"
    snapshot = folder / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text(revision, encoding="utf-8")
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}), encoding="utf-8"
    )
    (snapshot / "model-1.safetensors").write_bytes(b"x")
    if complete:
        (snapshot / "model-2.safetensors").write_bytes(b"x")
    return Path(root)


def _tree(tmp_path):
    home = tmp_path / "home"
    work = home / "project" / "run"
    work.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    return home, work, elsewhere


def test_token_found_in_parent_dir_and_value_never_logged(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    (work.parent / "hf_upload_token.txt").write_text(f"﻿{SECRET}\n", encoding="utf-8")
    lines = []

    token, path = discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lines.append)

    assert token == SECRET
    assert path == (work.parent / "hf_upload_token.txt").resolve()
    assert any(f"{work.parent.resolve()}: found hf_upload_token.txt" in line for line in lines)
    assert any(f"{work.resolve()}: not found" in line for line in lines)
    assert not any(SECRET in line for line in lines)


def test_env_token_wins_over_files(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    (work / "hf_upload_token").write_text("file-token", encoding="utf-8")
    lines = []

    env = {"HF_UPLOAD_TOKEN": " env-token "}

    token, path = discover.find_token(work, env=env, cwd=elsewhere, home=home, log=lines.append)

    assert (token, path) == ("env-token", None)
    assert not any("env-token" in line for line in lines)


def test_workdir_wins_over_cwd_and_parents(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    (work / "hf_upload_token").write_text("in-work", encoding="utf-8")
    (elsewhere / "hf_upload_token").write_text("in-cwd", encoding="utf-8")
    (work.parent / "hf_upload_token").write_text("in-parent", encoding="utf-8")

    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None)[0] == "in-work"
    (work / "hf_upload_token").unlink()
    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None)[0] == "in-cwd"
    (elsewhere / "hf_upload_token").unlink()
    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None)[0] == "in-parent"


def test_walk_stops_at_home(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    (tmp_path / "hf_upload_token").write_text("above-home", encoding="utf-8")

    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None) == (None, None)
    (home / "hf_upload_token").write_text("in-home", encoding="utf-8")
    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None)[0] == "in-home"


def test_walk_outside_home_is_limited_to_the_parent_limit(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    base = tmp_path / "base"
    work = base.joinpath(*"abcde") / "run"
    work.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert discover.PARENT_LIMIT == 3
    (base / "a" / "hf_upload_token").write_text("too-far", encoding="utf-8")
    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None) == (None, None)
    near = work.parents[2]
    (near / "hf_upload_token").write_text("near", encoding="utf-8")
    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None)[0] == "near"


def test_slurm_submit_dir_is_searched(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    submit = tmp_path / "submit"
    submit.mkdir()
    (submit / "hf_upload_token.txt").write_text("from-submit", encoding="utf-8")

    token, path = discover.find_token(
        work, env={"SLURM_SUBMIT_DIR": str(submit)}, cwd=elsewhere, home=home, log=lambda line: None
    )

    assert token == "from-submit"
    assert path == (submit / "hf_upload_token.txt").resolve()


def test_empty_token_files_are_skipped(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    (work / "hf_upload_token.txt").write_text("  \n", encoding="utf-8")
    (work / "hf_upload_token").write_text("", encoding="utf-8")
    (work.parent / "hf_upload_token").write_text("real", encoding="utf-8")

    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None)[0] == "real"


def test_token_roots_are_ordered_and_deduplicated(tmp_path):
    home, work, elsewhere = _tree(tmp_path)

    roots = discover.token_roots(work, cwd=work, environ={"SLURM_SUBMIT_DIR": str(elsewhere)}, home=home)

    assert roots == [work.resolve(), elsewhere.resolve(), work.parent.resolve(), home.resolve()]


def test_token_file_owned_by_another_user_is_skipped_and_logged(tmp_path, monkeypatch):
    home, work, elsewhere = _tree(tmp_path)
    (work / "hf_upload_token.txt").write_text(SECRET, encoding="utf-8")
    (work.parent / "hf_upload_token.txt").write_text("parent-owned-token", encoding="utf-8")
    owner = (work / "hf_upload_token.txt").stat().st_uid
    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        result = real_stat(self, *args, **kwargs)
        if self.name.startswith("hf_upload_token") and self.parent.resolve() == work.resolve():
            return SimpleNamespace(st_uid=owner + 1, st_mode=result.st_mode, st_size=result.st_size)
        return result

    monkeypatch.setattr(discover.os, "getuid", lambda: owner, raising=False)
    monkeypatch.setattr(Path, "stat", stat)
    lines = []

    token, path = discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lines.append)

    assert token == "parent-owned-token"
    assert any("skipped (owned by another user)" in line and str(work.resolve()) in line for line in lines)
    assert not any(SECRET in line or "parent-owned-token" in line for line in lines)


def test_token_file_is_accepted_when_the_platform_has_no_getuid(tmp_path, monkeypatch):
    home, work, elsewhere = _tree(tmp_path)
    (work / "hf_upload_token.txt").write_text(SECRET, encoding="utf-8")
    monkeypatch.delattr(discover.os, "getuid", raising=False)

    assert discover.find_token(work, env={}, cwd=elsewhere, home=home, log=lambda line: None)[0] == SECRET


def test_cache_candidates_are_ordered_and_deduplicated(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    environ = {"HF_HOME": str(work / "hf_cache"), "SLURM_SUBMIT_DIR": str(elsewhere)}

    found = discover.cache_candidates(work, cwd=work, environ=environ, home=home)

    assert found == [
        (work / "hf_cache").resolve(),
        (elsewhere / "hf_cache").resolve(),
        (home / ".cache" / "huggingface").resolve(),
    ]


def test_current_hf_home_with_the_complete_snapshot_is_kept(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    current = _snapshot(tmp_path / "current")
    lines = []

    chosen = discover.select_hf_home(
        MODEL, REVISION, work, environ={"HF_HOME": str(current)}, cwd=elsewhere, home=home, log=lines.append
    )

    assert chosen == current.resolve()


def test_alternate_cache_is_selected_when_complete(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    alternate = _snapshot(elsewhere / "hf_cache")
    lines = []

    chosen = discover.select_hf_home(MODEL, REVISION, work, environ={}, cwd=elsewhere, home=home, log=lines.append)

    assert chosen == alternate.resolve()
    assert any("hf_cache" in line and "using" in line for line in lines)
    assert any(str((work / "hf_cache").resolve()) in line for line in lines)


def test_partial_snapshot_is_skipped(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    _snapshot(work / "hf_cache", complete=False)
    good = _snapshot(home / ".cache" / "huggingface")
    lines = []

    chosen = discover.select_hf_home(MODEL, REVISION, work, environ={}, cwd=elsewhere, home=home, log=lines.append)

    assert chosen == good.resolve()
    assert any("hf_cache" in line and "no complete snapshot" in line for line in lines)


def test_read_only_cache_is_skipped(tmp_path, monkeypatch):
    home, work, elsewhere = _tree(tmp_path)
    locked = _snapshot(work / "hf_cache")
    open_cache = _snapshot(elsewhere / "hf_cache")
    real_mkstemp = discover.tempfile.mkstemp

    def mkstemp(*args, dir=None, **kwargs):
        if dir is not None and Path(dir).resolve() == locked.resolve():
            raise PermissionError("read-only")
        return real_mkstemp(*args, dir=dir, **kwargs)

    monkeypatch.setattr(discover.tempfile, "mkstemp", mkstemp)
    lines = []

    chosen = discover.select_hf_home(MODEL, REVISION, work, environ={}, cwd=elsewhere, home=home, log=lines.append)

    assert chosen == open_cache.resolve()
    assert any("not writable" in line for line in lines)


def test_nothing_found_falls_back_to_the_workdir_cache(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    lines = []

    chosen = discover.select_hf_home(MODEL, REVISION, work, environ={}, cwd=elsewhere, home=home, log=lines.append)

    assert chosen == (work / "hf_cache").resolve()
    assert any("no complete" in line for line in lines)


def test_hf_home_that_is_set_but_empty_is_chosen_over_the_workdir_cache(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    parent_home = tmp_path / "parent_hf"
    lines = []

    chosen = discover.select_hf_home(
        MODEL, REVISION, work, environ={"HF_HOME": str(parent_home)}, cwd=elsewhere, home=home, log=lines.append
    )

    assert chosen == parent_home.resolve()
    assert parent_home.is_dir()
    assert list(parent_home.iterdir()) == []
    assert any(str(parent_home.resolve()) in line for line in lines)
    assert not (work / "hf_cache").exists()


def test_hf_home_that_cannot_be_written_falls_back_to_the_workdir_cache(tmp_path, monkeypatch):
    home, work, elsewhere = _tree(tmp_path)
    locked = tmp_path / "locked_hf"
    locked.mkdir()
    real_mkstemp = discover.tempfile.mkstemp

    def mkstemp(*args, dir=None, **kwargs):
        if dir is not None and Path(dir).resolve() == locked.resolve():
            raise PermissionError("read-only")
        return real_mkstemp(*args, dir=dir, **kwargs)

    monkeypatch.setattr(discover.tempfile, "mkstemp", mkstemp)

    chosen = discover.select_hf_home(
        MODEL, REVISION, work, environ={"HF_HOME": str(locked)}, cwd=elsewhere, home=home, log=lambda line: None
    )

    assert chosen == (work / "hf_cache").resolve()


def test_writability_probe_leaves_nothing_behind_and_creates_the_directory(tmp_path):
    target = tmp_path / "new" / "hf"

    assert discover.writable(target) is True
    assert target.is_dir() and list(target.iterdir()) == []


def test_complete_snapshot_elsewhere_still_beats_an_empty_hf_home(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    parent_home = tmp_path / "parent_hf"
    alternate = _snapshot(elsewhere / "hf_cache")

    chosen = discover.select_hf_home(
        MODEL, REVISION, work, environ={"HF_HOME": str(parent_home)}, cwd=elsewhere, home=home, log=lambda line: None
    )

    assert chosen == alternate.resolve()


def _job(tmp_path, **extra):
    return write_job(tmp_path / "jobs" / "pinned", name="pinned", **extra)


def test_apply_hf_home_sets_the_environment_for_vllm_jobs_only(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    job = _job(tmp_path, revision=REVISION)
    environ = {}

    chosen = discover.apply_hf_home(job, work, environ=environ, log=lambda line: None)

    assert chosen == (work / "hf_cache").resolve()
    assert environ["HF_HOME"] == str(chosen)


def test_apply_hf_home_leaves_fake_and_hosted_jobs_alone(tmp_path):
    home, work, elsewhere = _tree(tmp_path)
    from popper_upgrade.tests.fakes import HOSTED_MODEL

    vllm = _job(tmp_path, revision=REVISION)
    fake = {"POPPER_FAKE_BACKEND": "1"}
    assert discover.apply_hf_home(vllm, work, environ=fake, log=lambda line: None) is None
    assert "HF_HOME" not in fake
    hosted = write_job(tmp_path / "jobs" / "hosted", name="hosted", model=HOSTED_MODEL)
    environ = {}
    assert discover.apply_hf_home(hosted, work, environ=environ, log=lambda line: None) is None
    assert environ == {}


def test_alternate_cache_selected_and_hf_home_set_before_gate(job_env, monkeypatch):
    cwd = job_env.tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    model_id = "casperhansen/llama-3.3-70b-instruct-awq"
    alternate = _snapshot(cwd / "hf_cache", model=model_id)
    job = write_job(job_env.tmp_path / "jobs" / "pinned", name="pinned", revision=REVISION)
    order = []
    real_apply = job_module.apply_hf_home
    real_gate = job_module._gate

    def apply(*args, **kwargs):
        order.append("apply")
        return real_apply(*args, **kwargs)

    def gate(*args, **kwargs):
        order.append(("gate", os.environ.get("HF_HOME")))
        return real_gate(*args, **kwargs)

    monkeypatch.setattr(job_module, "apply_hf_home", apply)
    monkeypatch.setattr(job_module, "_gate", gate)

    job_module.run_job(job["dir"], job_env.workdir, skip_preflight=True, workers=1)

    assert order[0] == "apply"
    assert order[1] == ("gate", str(alternate.resolve()))
    assert os.environ["HF_HOME"] == str(alternate.resolve())
