import os
import tempfile
from pathlib import Path

from cluster import fetch, preflight

TOKEN_ENV = "HF_UPLOAD_TOKEN"
TOKEN_NAMES = ("hf_upload_token", "hf_upload_token.txt")
PARENT_LIMIT = 3
SUBMIT_ENV = "SLURM_SUBMIT_DIR"
CACHE_DIR = "hf_cache"
HOME_CACHE = Path(".cache") / "huggingface"


def _resolved(path):
    return Path(path).resolve()


def _home(home):
    return _resolved(Path.home() if home is None else home)


def _cwd(cwd):
    return _resolved(Path.cwd() if cwd is None else cwd)


def _parents(workdir, home):
    if workdir == home:
        return []
    if home in workdir.parents:
        walked = []
        for parent in workdir.parents:
            if parent == home:
                break
            walked.append(parent)
        return walked
    return list(workdir.parents)[:PARENT_LIMIT]


def token_roots(workdir, cwd=None, environ=None, home=None):
    environ = os.environ if environ is None else environ
    workdir = _resolved(workdir)
    home = _home(home)
    roots = [workdir, _cwd(cwd)]
    if environ.get(SUBMIT_ENV):
        roots.append(_resolved(environ[SUBMIT_ENV]))
    roots += _parents(workdir, home)
    roots.append(home)
    return list(dict.fromkeys(roots))


def _foreign(path):
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return False
    try:
        return path.stat().st_uid != getuid()
    except OSError:
        return False


def _read_token(root, log=print):
    for name in TOKEN_NAMES:
        path = root / name
        if not path.is_file():
            continue
        if _foreign(path):
            log(f"token search: {root}: {name} skipped (owned by another user)")
            continue
        try:
            token = path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if token:
            return token, name, path
    return None, None, None


def find_token(workdir, env=None, cwd=None, home=None, log=print):
    env = os.environ if env is None else env
    token = (env.get(TOKEN_ENV) or "").strip()
    if token:
        log(f"token search: {TOKEN_ENV} is set")
        return token, None
    for root in token_roots(workdir, cwd, env, home):
        token, name, path = _read_token(root, log)
        if token:
            log(f"token search: {root}: found {name}")
            return token, path
        log(f"token search: {root}: not found")
    return None, None


def writable(path):
    try:
        Path(path).mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=path, prefix=".write_test_")
    except OSError:
        return False
    os.close(descriptor)
    try:
        os.unlink(name)
    except OSError:
        return False
    return True


def cache_candidates(workdir, cwd=None, environ=None, home=None):
    environ = os.environ if environ is None else environ
    candidates = []
    if environ.get("HF_HOME"):
        candidates.append(_resolved(environ["HF_HOME"]))
    candidates.append(_resolved(workdir) / CACHE_DIR)
    candidates.append(_cwd(cwd) / CACHE_DIR)
    if environ.get(SUBMIT_ENV):
        candidates.append(_resolved(environ[SUBMIT_ENV]) / CACHE_DIR)
    candidates.append(_home(home) / HOME_CACHE)
    return list(dict.fromkeys(candidates))


def select_hf_home(model_id, revision, workdir, environ=None, cwd=None, home=None, log=print):
    for candidate in cache_candidates(workdir, cwd, environ, home):
        if not fetch.weights_cached(model_id, revision, home=candidate):
            log(f"weights search: {candidate}: skipped, no complete snapshot of {model_id}")
        elif not writable(candidate):
            log(f"weights search: {candidate}: skipped, not writable")
        else:
            log(f"weights search: {candidate}: using it, the complete snapshot of {model_id} is there")
            return candidate
    environ = os.environ if environ is None else environ
    current = environ.get("HF_HOME")
    if current and writable(_resolved(current)):
        log(f"weights search: no complete snapshot of {model_id} found; downloading into HF_HOME {_resolved(current)}")
        return _resolved(current)
    fallback = _resolved(workdir) / CACHE_DIR
    log(f"weights search: no complete snapshot of {model_id} found; downloading into {fallback}")
    return fallback


def apply_hf_home(job, workdir, environ=None, log=print):
    environ = os.environ if environ is None else environ
    model = preflight.model_row(job)
    if model["backend"] != "vllm" or environ.get("POPPER_FAKE_BACKEND"):
        return None
    chosen = select_hf_home(model["served_model_id"], model.get("revision"), workdir, environ=environ, log=log)
    environ["HF_HOME"] = str(chosen)
    return chosen
