import io
import json
import socket
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from cluster import hfstore


class FakeApi:
    def __init__(self, fail_times=0, unreachable=False, remote=(), block=None):
        self.fail_times = fail_times
        self.unreachable = unreachable
        self.remote = list(remote)
        self.block = block
        self.uploaded = []
        self.deleted = []
        self.created = []
        self.calls = []

    def create_repo(self, **kwargs):
        self.created.append(kwargs)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type=None, **kwargs):
        self.calls.append(("upload", repo_id, repo_type))
        if self.block is not None:
            self.block.wait()
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("boom SECRET")
        self.uploaded.append(path_in_repo)
        self.remote.append(path_in_repo)

    def delete_file(self, path_in_repo, repo_id, *, repo_type=None, **kwargs):
        self.calls.append(("delete", repo_id, repo_type))
        self.deleted.append(path_in_repo)
        if path_in_repo in self.remote:
            self.remote.remove(path_in_repo)

    def list_repo_files(self, repo_id, *, repo_type=None, **kwargs):
        self.calls.append(("list", repo_id, repo_type))
        if self.unreachable:
            raise ConnectionError("down SECRET")
        return list(self.remote)

    def hf_hub_download(self, repo_id, filename, *, repo_type=None, local_dir=None, **kwargs):
        self.calls.append(("download", repo_id, repo_type))
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
        return str(target)


def test_token_resolution_order(tmp_path):
    (tmp_path / "hf_upload_token.txt").write_text("\ufefffile-tok\n", encoding="utf-8")
    assert hfstore.resolve_token(tmp_path, {}) == "file-tok"
    assert hfstore.resolve_token(tmp_path, {"HF_UPLOAD_TOKEN": "env-tok"}) == "env-tok"


def test_token_resolution_without_extension_and_missing(tmp_path):
    assert hfstore.resolve_token(tmp_path, {}) is None
    (tmp_path / "hf_upload_token").write_text("plain\n", encoding="utf-8")
    assert hfstore.resolve_token(tmp_path, {}) == "plain"


def test_redact_masks_token():
    assert "SECRET" not in hfstore.redact("a SECRET b", "SECRET")
    assert hfstore.redact("a b", None) == "a b"


def test_token_redacted_and_backlog_pushed_after_restart(tmp_path, capsys):
    part = tmp_path / "p1.tar.gz"
    part.write_bytes(b"x")
    store = hfstore.HfStore(
        tmp_path, "snap", token="SECRET", api=FakeApi(fail_times=10**9), sleep=lambda s: time.sleep(0.01)
    )
    store.enqueue("parts", "p1", part)
    assert store.flush(timeout=0.3) is False
    out = capsys.readouterr()
    assert "SECRET" not in out.out + out.err
    assert "p1" not in json.loads((tmp_path / hfstore.LEDGER).read_text())["pushed"]
    healthy = FakeApi()
    again = hfstore.HfStore(tmp_path, "snap", token="SECRET", api=healthy, sleep=lambda s: None)
    again.enqueue_backlog(tmp_path)
    assert again.flush(timeout=5) and healthy.uploaded == ["snap/parts/p1.tar.gz"]
    assert json.loads((tmp_path / hfstore.LEDGER).read_text())["pushed"] == ["snap/parts/p1.tar.gz"]
    third = hfstore.HfStore(tmp_path, "snap", token="SECRET", api=healthy, sleep=lambda s: None)
    third.enqueue_backlog(tmp_path)
    assert third.flush(timeout=5) and healthy.uploaded == ["snap/parts/p1.tar.gz"]
    for item in (store, again, third):
        item.close()


def test_retry_backoff_then_success(tmp_path):
    part = tmp_path / "p2.tar.gz"
    part.write_bytes(b"x")
    sleeps = []
    api = FakeApi(fail_times=2)
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=sleeps.append)
    store.enqueue("archives", "p2", part)
    assert store.flush(timeout=5) is True
    assert sleeps == [1, 2]
    assert api.uploaded == ["snap/archives/p2.tar.gz"]
    assert {call[2] for call in api.calls} == {"dataset"}
    store.close()


def test_learn_uses_namespace_root(tmp_path):
    archive = tmp_path / "learn.tar.gz"
    archive.write_bytes(b"x")
    api = FakeApi()
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=lambda s: None)
    store.enqueue("learn", "learn", archive)
    assert store.flush(timeout=5)
    assert api.uploaded == ["snap/learn.tar.gz"]
    got = store.pull_learn(tmp_path / "dl")
    assert got is not None and got.name == "learn.tar.gz"
    assert hfstore.HfStore(tmp_path, "other", token="t", api=api).pull_learn(tmp_path / "x") is None
    store.close()


def test_pull_missing_downloads_only_unknown_parts(tmp_path):
    api = FakeApi(remote=["snap/parts/a.tar.gz", "snap/parts/b.tar.gz", "other/parts/c.tar.gz"])
    got = hfstore.HfStore(tmp_path, "snap", token="t", api=api).pull_missing({"a"}, tmp_path / "dl")
    assert [p.name for p in got] == ["b.tar.gz"]


def test_no_token_is_disabled_and_unreachable_does_not_raise(tmp_path):
    assert hfstore.HfStore(tmp_path, "snap", token=None).enabled is False
    down = hfstore.HfStore(tmp_path, "snap", token="t", api=FakeApi(unreachable=True))
    assert down.reachable() is False and down.pull_missing(set(), tmp_path / "d") == []


def test_reachable_never_creates_repo(tmp_path):
    api = FakeApi()
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, repo_id="u/r")
    assert store.reachable() is True
    assert api.created == []
    assert api.calls == [("list", "u/r", "dataset")]


def test_disabled_store_is_inert(tmp_path):
    part = tmp_path / "p.tar.gz"
    part.write_bytes(b"x")
    store = hfstore.HfStore(tmp_path, "snap", token=None)
    store.enqueue("parts", "p", part)
    assert store.flush(timeout=1) is True
    assert store.reachable() is False and store.pull_learn(tmp_path / "d") is None
    assert not (tmp_path / hfstore.LEDGER).exists()
    store.close()


def test_repo_default_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("POPPER_HF_REPO", raising=False)
    assert hfstore.HfStore(tmp_path, "s", token="t", api=FakeApi()).repo_id == hfstore.DEFAULT_REPO
    monkeypatch.setenv("POPPER_HF_REPO", "a/b")
    assert hfstore.HfStore(tmp_path, "s", token="t", api=FakeApi()).repo_id == "a/b"


def _learn_tar(path, snapshot_id):
    data = json.dumps({"snapshot_id": snapshot_id}).encode()
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("freeze.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return Path(path)


class TarApi(FakeApi):
    def __init__(self, remote_freeze=None, **kwargs):
        super().__init__(**kwargs)
        self.remote_freeze = remote_freeze

    def hf_hub_download(self, repo_id, filename, *, repo_type=None, local_dir=None, **kwargs):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        _learn_tar(target, self.remote_freeze)
        return str(target)


def test_failed_upload_is_requeued_with_capped_exponential_backoff_and_never_dropped(tmp_path):
    part = tmp_path / "p.tar.gz"
    part.write_bytes(b"x")
    sleeps = []
    api = FakeApi(fail_times=14)
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=sleeps.append)
    store.enqueue("parts", "p", part)

    assert store.flush(timeout=5) is True

    assert api.uploaded == ["snap/parts/p.tar.gz"]
    assert sleeps == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 600, 600, 600, 600]
    store.close()


class _RateLimited(Exception):
    def __init__(self, retry_after):
        super().__init__("429 too many requests")
        self.response = SimpleNamespace(status_code=429, headers={"Retry-After": retry_after})


def test_http_429_retry_after_is_honoured(tmp_path):
    part = tmp_path / "p.tar.gz"
    part.write_bytes(b"x")
    sleeps = []

    class Limited(FakeApi):
        def upload_file(self, **kwargs):
            if not sleeps:
                raise _RateLimited("7")
            super().upload_file(**kwargs)

    store = hfstore.HfStore(tmp_path, "snap", token="t", api=Limited(), sleep=sleeps.append)
    store.enqueue("parts", "p", part)

    assert store.flush(timeout=5) is True
    assert sleeps == [7]
    store.close()


def test_one_failing_item_does_not_stop_the_others(tmp_path):
    bad, good = tmp_path / "bad.tar.gz", tmp_path / "good.tar.gz"
    bad.write_bytes(b"x")
    good.write_bytes(b"y")

    class Picky(FakeApi):
        def upload_file(self, *, path_or_fileobj, **kwargs):
            if path_or_fileobj.endswith("bad.tar.gz"):
                raise RuntimeError("rejected")
            super().upload_file(path_or_fileobj=path_or_fileobj, **kwargs)

    api = Picky()
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=lambda s: time.sleep(0.01))
    store.enqueue("parts", "bad", bad)
    store.enqueue("parts", "good", good)

    assert store.flush(timeout=0.5) is False
    assert api.uploaded == ["snap/parts/good.tar.gz"]
    store.close()


def test_backlog_covers_parts_learn_and_result_archives(tmp_path):
    parts = tmp_path / "bundle" / "parts"
    parts.mkdir(parents=True)
    (parts / "p1.tar.gz").write_bytes(b"x")
    (tmp_path / "learn.tar.gz").write_bytes(b"x")
    (tmp_path / "popper_results_demo_part01_1.tar.gz").write_bytes(b"x")
    (tmp_path / "popper_diagnostics_demo_1.tar.gz").write_bytes(b"x")
    api = FakeApi()
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=lambda s: None)

    store.enqueue_backlog(parts)

    assert store.flush(timeout=5) is True
    assert sorted(api.uploaded) == [
        "snap/archives/popper_results_demo_part01_1.tar.gz",
        "snap/diagnostics/popper_diagnostics_demo_1.tar.gz",
        "snap/learn.tar.gz",
        "snap/parts/p1.tar.gz",
    ]
    store.close()


def test_hung_listing_times_out_and_reports_unreachable(tmp_path):
    release = threading.Event()

    class Hung(FakeApi):
        def list_repo_files(self, repo_id, **kwargs):
            release.wait(10)
            return []

    store = hfstore.HfStore(tmp_path, "snap", token="t", api=Hung(), list_timeout_s=0.1)
    started = time.monotonic()

    assert store.reachable() is False
    assert store.pull_missing(set(), tmp_path / "d") == []
    assert store.pull_learn(tmp_path / "d") is None

    assert time.monotonic() - started < 3
    release.set()


def test_hung_download_and_upload_are_bounded(tmp_path):
    release = threading.Event()
    part = tmp_path / "p.tar.gz"
    part.write_bytes(b"x")

    class Hung(FakeApi):
        def hf_hub_download(self, *args, **kwargs):
            release.wait(10)

        def upload_file(self, **kwargs):
            if not self.calls:
                self.calls.append("hung")
                release.wait(10)
            super().upload_file(**kwargs)

    api = Hung(remote=["snap/parts/a.tar.gz"])
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=lambda s: None, transfer_timeout_s=0.1)

    assert store.pull_missing(set(), tmp_path / "d") == []
    store.enqueue("parts", "p", part)
    assert store.flush(timeout=5) is True
    assert api.uploaded == ["snap/parts/p.tar.gz"]
    release.set()
    store.close()


def test_worker_thread_survives_ledger_and_processing_errors(tmp_path, monkeypatch):
    first, second = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    first.write_bytes(b"x")
    second.write_bytes(b"y")
    api = FakeApi()
    store = hfstore.HfStore(tmp_path, "snap", token="SECRET", api=api, sleep=lambda s: None)
    original = store._save_ledger
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk full SECRET")
        original()

    monkeypatch.setattr(store, "_save_ledger", flaky)
    store.enqueue("parts", "a", first)
    assert store.flush(timeout=5) is True
    store.enqueue("parts", "b", second)

    assert store.flush(timeout=5) is True
    assert api.uploaded == ["snap/parts/a.tar.gz", "snap/parts/b.tar.gz"]
    assert store._thread.is_alive()
    store.close()


def test_missing_file_is_dropped_without_killing_the_thread(tmp_path):
    api = FakeApi()
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=lambda s: None)
    store.enqueue("parts", "gone", tmp_path / "gone.tar.gz")
    present = tmp_path / "p.tar.gz"
    present.write_bytes(b"x")
    store.enqueue("parts", "p", present)

    assert store.flush(timeout=5) is True
    assert api.uploaded == ["snap/parts/p.tar.gz"]
    store.close()


def test_learn_upload_never_overwrites_a_different_remote_freeze(tmp_path, capsys):
    local = _learn_tar(tmp_path / "learn.tar.gz", "f2")
    api = TarApi(remote_freeze="f1", remote=["snap/learn.tar.gz"])
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=api, sleep=lambda s: None)

    store.enqueue("learn", "learn", local)

    assert store.flush(timeout=5) is True
    assert api.uploaded == ["snap/learn-f2.tar.gz"]
    assert "WARNING" in capsys.readouterr().err
    assert "snap/learn-f2.tar.gz" in json.loads((tmp_path / hfstore.LEDGER).read_text())["pushed"]
    store.enqueue("learn", "learn", local)
    assert store.flush(timeout=5) is True
    assert api.uploaded == ["snap/learn-f2.tar.gz"]
    store.close()


def test_learn_upload_skips_an_identical_remote_freeze_and_uploads_when_absent(tmp_path):
    local = _learn_tar(tmp_path / "learn.tar.gz", "f1")
    same = TarApi(remote_freeze="f1", remote=["snap/learn.tar.gz"])
    store = hfstore.HfStore(tmp_path, "snap", token="t", api=same, sleep=lambda s: None)
    store.enqueue("learn", "learn", local)
    assert store.flush(timeout=5) is True
    assert same.uploaded == []
    store.close()

    fresh = TarApi()
    other = hfstore.HfStore(tmp_path / "w2", "snap", token="t", api=fresh, sleep=lambda s: None)
    other.enqueue("learn", "learn", local)
    assert other.flush(timeout=5) is True
    assert fresh.uploaded == ["snap/learn.tar.gz"]
    other.close()


def test_probe_write_uploads_then_deletes_in_the_run_namespace(tmp_path):
    api = FakeApi()
    store = hfstore.HfStore(tmp_path, "ns", token="tok", api=api)

    assert store.probe_write() == (True, "ok", None)

    assert len(api.uploaded) == 1
    assert api.uploaded[0].startswith("ns/probe/") and api.uploaded[0].endswith(".txt")
    assert api.deleted == api.uploaded
    assert api.remote == []
    assert [call[0] for call in api.calls] == ["upload", "delete"]
    assert store._pushed == set()


def test_probe_write_reports_without_raising_and_redacts(tmp_path):
    api = FakeApi(fail_times=1)
    store = hfstore.HfStore(tmp_path, "ns", token="SECRET", api=api)

    ok, detail, kind = store.probe_write()

    assert ok is False
    assert kind == "other"
    assert "boom" in detail and "SECRET" not in detail and "***" in detail
    assert api.deleted == []


def test_probe_write_reports_a_failed_delete(tmp_path):
    api = FakeApi()

    def refuse(path_in_repo, repo_id, **kwargs):
        raise PermissionError("no delete SECRET")

    api.delete_file = refuse
    store = hfstore.HfStore(tmp_path, "ns", token="SECRET", api=api)

    ok, detail, kind = store.probe_write()

    assert ok is False
    assert kind == "other"
    assert "no delete" in detail and "SECRET" not in detail


def test_probe_write_returns_within_the_timeout_when_hf_hangs(tmp_path):
    release = threading.Event()
    store = hfstore.HfStore(tmp_path, "ns", token="tok", api=FakeApi(block=release))
    started = time.monotonic()

    ok, detail, kind = store.probe_write(timeout=0.2)

    release.set()
    assert time.monotonic() - started < 2
    assert ok is False
    assert kind == "timeout"
    assert "no answer within 0.2 s" in detail


def test_probe_write_is_skipped_without_a_token(tmp_path):
    api = FakeApi()
    store = hfstore.HfStore(tmp_path, "ns", token=None, api=api)

    assert store.probe_write() == (True, "skipped: no token", None)
    assert api.calls == []


def _http_error(status):
    from huggingface_hub.errors import HfHubHTTPError

    response = requests.Response()
    response.status_code = status
    return HfHubHTTPError(f"{status} SECRET", response=response)


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (_http_error(401), "auth"),
        (_http_error(403), "auth"),
        (_http_error(500), "other"),
        (_http_error(429), "other"),
        (ConnectionError("down"), "network"),
        (TimeoutError("slow"), "timeout"),
        (socket.gaierror("no name"), "network"),
        (requests.exceptions.ConnectionError("refused"), "network"),
        (requests.exceptions.ReadTimeout("slow"), "timeout"),
        (PermissionError("denied"), "other"),
        (RuntimeError("odd"), "other"),
    ],
)
def test_probe_write_classifies_the_failure(tmp_path, error, kind):
    api = FakeApi()

    def refuse(**kwargs):
        raise error

    api.upload_file = refuse
    store = hfstore.HfStore(tmp_path, "ns", token="SECRET", api=api)

    ok, detail, found = store.probe_write()

    assert (ok, found) == (False, kind)
    assert "SECRET" not in detail


def test_probe_write_classifies_a_wrapped_http_error_by_its_cause(tmp_path):
    api = FakeApi()

    def refuse(**kwargs):
        raise RuntimeError("upload failed") from _http_error(403)

    api.upload_file = refuse
    store = hfstore.HfStore(tmp_path, "ns", token="SECRET", api=api)

    assert store.probe_write()[2] == "auth"


def test_probe_constants():
    assert hfstore.PROBE_TIMEOUT_S == 60
    assert hfstore.REQUIRE_HF_ENV == "POPPER_REQUIRE_HF"
