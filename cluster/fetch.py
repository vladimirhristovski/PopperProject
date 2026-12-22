import http.client
import json
import os
import shutil
import socket
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

HUB_TIMEOUT_S = 15
DEFAULT_ENDPOINT = "https://huggingface.co"
GB = 1024**3
TOO_MANY_REQUESTS = 429
REQUEST_TIMEOUT = 408
SERVER_ERROR = 500
SERVING_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja", "*.py"]
WEIGHT_INDEX = "model.safetensors.index.json"
SINGLE_WEIGHTS = "model.safetensors"
CONFIG = "config.json"


class DownloadError(Exception):
    def __init__(self, message, retryable=False):
        super().__init__(message)
        self.retryable = retryable


def _transient(error):
    import requests
    import urllib3

    network = (
        ConnectionError,
        TimeoutError,
        socket.gaierror,
        http.client.IncompleteRead,
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
        requests.exceptions.ContentDecodingError,
        urllib3.exceptions.ProtocolError,
        urllib3.exceptions.IncompleteRead,
    )
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status is not None:
            return status in (TOO_MANY_REQUESTS, REQUEST_TIMEOUT) or status >= SERVER_ERROR
        if isinstance(error, network):
            return True
        error = error.__cause__ or error.__context__
    return False


def hf_home():
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")


def _model_dir(model_id, home=None):
    root = Path(home) if home is not None else hf_home()
    return root / "hub" / f"models--{model_id.replace('/', '--')}"


def delete_model(model_id, home=None):
    path = _model_dir(model_id, home)
    existed = path.exists()
    shutil.rmtree(path, ignore_errors=True)
    return existed


def is_cached(model_id, revision=None, home=None):
    if revision:
        return (_model_dir(model_id, home) / "snapshots" / revision).is_dir()
    return (_model_dir(model_id, home) / "refs" / "main").is_file()


def _snapshot_dir(model_id, revision=None, home=None):
    if revision:
        return _model_dir(model_id, home) / "snapshots" / revision
    try:
        sha = (_model_dir(model_id, home) / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return _model_dir(model_id, home) / "snapshots" / sha if sha else None


def weights_cached(model_id, revision=None, home=None):
    if not is_cached(model_id, revision, home):
        return False
    snapshot = _snapshot_dir(model_id, revision, home)
    if snapshot is None or not (snapshot / CONFIG).exists():
        return False
    index = snapshot / WEIGHT_INDEX
    if not index.is_file():
        return (snapshot / SINGLE_WEIGHTS).exists()
    try:
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False
    return bool(shards) and all((snapshot / name).exists() for name in shards)


def hub_endpoint():
    return os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT


def hub_unreachable():
    request = urllib.request.Request(hub_endpoint(), method="HEAD")
    try:
        urllib.request.urlopen(request, timeout=HUB_TIMEOUT_S).close()
    except urllib.error.HTTPError:
        return None
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    return None


def folder_size_gb(path):
    total = sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file())
    return total / GB


def download_model(model_id, revision=None, say=print):
    problem = hub_unreachable()
    if problem is not None:
        if is_cached(model_id, revision):
            say(f"Hugging Face is not reachable ({problem}); using the copy of {model_id} already in {hf_home()}.")
            return _model_dir(model_id)
        raise DownloadError(
            f"cannot reach Hugging Face at {hub_endpoint()} ({problem}); "
            f"the server needs internet access to it, or {model_id} must already be in {hf_home()}",
            retryable=True,
        )
    say(f"Downloading {model_id} into {hf_home()} (files already there are skipped)...")
    try:
        path = snapshot_download(
            model_id, revision=revision, cache_dir=str(hf_home() / "hub"), allow_patterns=SERVING_PATTERNS
        )
    except Exception as e:
        raise DownloadError(f"downloading {model_id} failed ({type(e).__name__}: {e})", retryable=_transient(e)) from e
    say(f"{model_id} is ready in {path}.")
    return Path(path)
