import json
import os
import queue
import socket
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from cluster.discover import find_token

DEFAULT_REPO = "vladimirhristovski/popper-qwen-results"
LEDGER = "hf_uploaded.json"
REPO_ENV = "POPPER_HF_REPO"
SUFFIX = ".tar.gz"
KINDS = ("parts", "archives", "learn", "data", "diagnostics")
REPO_TYPE = "dataset"
MAX_BACKOFF_S = 600
CLOSE_JOIN_S = 5
LIST_TIMEOUT_S = 60
TRANSFER_TIMEOUT_S = 1800
PROBE_TIMEOUT_S = 60
REQUIRE_HF_ENV = "POPPER_REQUIRE_HF"
LEARN_FILE = f"learn{SUFFIX}"
RESULTS_PATTERN = f"popper_results_*{SUFFIX}"
DATA_PATTERN = f"popper_data_*{SUFFIX}"
DIAGNOSTICS_PATTERN = f"popper_diagnostics_*{SUFFIX}"
FREEZE_FILE = "freeze.json"
TOO_MANY_REQUESTS = 429
AUTH_STATUSES = (401, 403)
AUTH, TIMEOUT, NETWORK, OTHER = "auth", "timeout", "network", "other"


def resolve_token(workdir, env=None):
    return find_token(workdir, env=env, log=lambda line: None)[0]


def redact(text, token):
    text = str(text)
    return text.replace(token, "***") if token else text


def _atomic_write(path, payload):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _bounded(call, timeout, *args, **kwargs):
    box = {}

    def target():
        try:
            box["value"] = call(*args, **kwargs)
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=target, name="hf-call", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"no answer within {timeout:g} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _retry_after(exc):
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != TOO_MANY_REQUESTS:
        return None
    try:
        return min(MAX_BACKOFF_S, max(0.0, float(response.headers.get("Retry-After"))))
    except (AttributeError, TypeError, ValueError):
        return None


def _status(exc):
    return getattr(getattr(exc, "response", None), "status_code", None)


def _kind(exc):
    import requests

    if _status(exc) in AUTH_STATUSES:
        return AUTH
    if getattr(exc, "response", None) is not None:
        return OTHER
    if isinstance(exc, (TimeoutError, requests.exceptions.Timeout)):
        return TIMEOUT
    if isinstance(exc, (ConnectionError, socket.gaierror, requests.exceptions.ConnectionError)):
        return NETWORK
    return OTHER


def classify(exc):
    seen = set()
    chain = []
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    kinds = [_kind(item) for item in chain]
    if AUTH in kinds:
        return AUTH
    return kinds[0]


def _freeze_id(path):
    try:
        with tarfile.open(path) as tar:
            member = tar.extractfile(FREEZE_FILE)
            return json.load(member).get("snapshot_id") if member else None
    except (OSError, ValueError, KeyError, AttributeError, tarfile.TarError):
        return None


class HfStore:
    def __init__(
        self,
        workdir,
        namespace,
        repo_id=None,
        token=None,
        api=None,
        sleep=None,
        list_timeout_s=LIST_TIMEOUT_S,
        transfer_timeout_s=TRANSFER_TIMEOUT_S,
    ):
        self.workdir = Path(workdir)
        self.namespace = namespace
        self.repo_id = repo_id or os.environ.get(REPO_ENV) or DEFAULT_REPO
        self.token = token or None
        self.enabled = bool(self.token)
        self._api = api
        self._closed = threading.Event()
        self._sleep = sleep or self._closed.wait
        self._list_timeout_s = list_timeout_s
        self._transfer_timeout_s = transfer_timeout_s
        self._queue = queue.Queue()
        self._cond = threading.Condition()
        self._pending = 0
        self._thread = None
        self._pushed = set()
        self._ledger = self.workdir / LEDGER
        if self.enabled:
            self._load_ledger()

    def _load_ledger(self):
        if self._ledger.is_file():
            try:
                self._pushed = set(json.loads(self._ledger.read_text(encoding="utf-8")).get("pushed", []))
            except (OSError, ValueError):
                self._pushed = set()
        else:
            self._save_ledger()

    def _save_ledger(self):
        self.workdir.mkdir(parents=True, exist_ok=True)
        _atomic_write(self._ledger, {"pushed": sorted(self._pushed)})

    def _client(self):
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self.token)
        return self._api

    def _log(self, message):
        print(f"hf store: {redact(message, self.token)}", file=sys.stderr, flush=True)

    def _remote(self, kind, name):
        if kind == "learn":
            return f"{self.namespace}/{LEARN_FILE}"
        return f"{self.namespace}/{kind}/{name}{SUFFIX}"

    def _listing(self):
        api = self._client()
        return _bounded(lambda: list(api.list_repo_files(self.repo_id, repo_type=REPO_TYPE)), self._list_timeout_s)

    def reachable(self):
        if not self.enabled:
            return False
        try:
            self._listing()
        except Exception as exc:
            self._log(f"unreachable: {type(exc).__name__}: {exc}")
            return False
        return True

    def probe_write(self, timeout=PROBE_TIMEOUT_S):
        if not self.enabled:
            return True, "skipped: no token", None
        remote = f"{self.namespace}/probe/{uuid.uuid4()}.txt"
        try:
            api = self._client()
            _bounded(
                api.upload_file,
                timeout,
                path_or_fileobj=b"ok",
                path_in_repo=remote,
                repo_id=self.repo_id,
                repo_type=REPO_TYPE,
            )
            _bounded(api.delete_file, timeout, remote, self.repo_id, repo_type=REPO_TYPE)
        except Exception as exc:
            return False, redact(f"{type(exc).__name__}: {exc}", self.token), classify(exc)
        return True, "ok", None

    def enqueue(self, kind, name, path):
        if not self.enabled:
            return
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        remote = self._remote(kind, name)
        with self._cond:
            if remote in self._pushed:
                return
            self._pending += 1
            if self._thread is None:
                self._closed.clear()
                self._thread = threading.Thread(target=self._drain, name="hf-store", daemon=True)
                self._thread.start()
        self._queue.put((remote, Path(path), 0))

    def enqueue_backlog(self, directory):
        if not self.enabled:
            return
        for path in sorted(Path(directory).glob(f"*{SUFFIX}")):
            self.enqueue("parts", path.name.removesuffix(SUFFIX), path)
        learn = self.workdir / LEARN_FILE
        if learn.is_file():
            self.enqueue("learn", "learn", learn)
        for path in sorted(self.workdir.glob(RESULTS_PATTERN)):
            self.enqueue("archives", path.name.removesuffix(SUFFIX), path)
        for path in sorted(self.workdir.glob(DATA_PATTERN)):
            self.enqueue("data", path.name.removesuffix(SUFFIX), path)
        for path in sorted(self.workdir.glob(DIAGNOSTICS_PATTERN)):
            self.enqueue("diagnostics", path.name.removesuffix(SUFFIX), path)

    def _drain(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            remote, path, failures = item
            try:
                self._attempt(remote, path)
            except Exception as exc:
                self._log(f"upload of {remote} failed (try {failures + 1}): {type(exc).__name__}: {exc}")
                self._queue.put((remote, path, failures + 1))
                self._sleep(_retry_after(exc) or min(MAX_BACKOFF_S, 2**failures))
                continue
            with self._cond:
                self._pending -= 1
                self._cond.notify_all()

    def _attempt(self, remote, path):
        if remote in self._pushed:
            return
        if not path.is_file():
            self._log(f"{path.name} is gone; nothing to upload for {remote}")
            return
        target = self._learn_target(path) if remote == self._remote("learn", "learn") else remote
        if target is None or target in self._pushed:
            return
        api = self._client()
        _bounded(
            api.upload_file,
            self._transfer_timeout_s,
            path_or_fileobj=str(path),
            path_in_repo=target,
            repo_id=self.repo_id,
            repo_type=REPO_TYPE,
        )
        self._record(target)

    def _record(self, remote):
        with self._cond:
            self._pushed.add(remote)
            try:
                self._save_ledger()
            except Exception as exc:
                self._log(f"ledger not saved: {type(exc).__name__}: {exc}")

    def _learn_target(self, path):
        main = self._remote("learn", "learn")
        if main not in self._listing():
            return main
        local = _freeze_id(path)
        if local is None:
            self._log(f"WARNING: {path.name} carries no freeze id and a learn archive already exists; not uploaded")
            return None
        with tempfile.TemporaryDirectory() as scratch:
            remote = self._fetch(main, scratch)
            if _freeze_id(remote) == local:
                self._record(main)
                return None
        self._log(
            f"WARNING: {main} already holds a different learned library; it is kept untouched and this one is "
            f"uploaded as learn-{local}{SUFFIX}"
        )
        return f"{self.namespace}/learn-{local}{SUFFIX}"

    def flush(self, timeout=None):
        if not self.enabled:
            return True
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._pending:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return True

    def _list(self):
        try:
            return self._listing()
        except Exception as exc:
            self._log(f"listing failed: {type(exc).__name__}: {exc}")
            return None

    def _fetch(self, remote, dest):
        api = self._client()
        return Path(
            _bounded(
                api.hf_hub_download,
                self._transfer_timeout_s,
                repo_id=self.repo_id,
                filename=remote,
                repo_type=REPO_TYPE,
                local_dir=str(dest),
            )
        )

    def _download(self, remote, dest):
        try:
            return self._fetch(remote, dest)
        except Exception as exc:
            self._log(f"download of {remote} failed: {type(exc).__name__}: {exc}")
            return None

    def pull_missing(self, have, dest):
        if not self.enabled:
            return []
        files = self._list()
        if files is None:
            return []
        prefix = f"{self.namespace}/parts/"
        pulled = []
        for remote in sorted(files):
            if not (remote.startswith(prefix) and remote.endswith(SUFFIX)):
                continue
            if remote[len(prefix) : -len(SUFFIX)] in have:
                continue
            path = self._download(remote, dest)
            if path is not None:
                pulled.append(path)
        return pulled

    def pull_data(self, dest):
        if not self.enabled:
            return []
        files = self._list()
        if files is None:
            return []
        prefix = f"{self.namespace}/data/"
        paths = (self._download(remote, dest) for remote in sorted(files) if remote.startswith(prefix))
        return [path for path in paths if path is not None]

    def pull_learn(self, dest):
        if not self.enabled:
            return None
        remote = self._remote("learn", "learn")
        files = self._list()
        if files is None or remote not in files:
            return None
        return self._download(remote, dest)

    def close(self):
        if self._thread is not None:
            self._closed.set()
            self._queue.put(None)
            self._thread.join(CLOSE_JOIN_S)
            self._thread = None
