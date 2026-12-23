import hashlib
import json
import os
import random
import shutil
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path

from cluster import fetch, store
from cluster.parallel import write_archive
from popper_upgrade.answers.generate import generate_model, read_partial
from popper_upgrade.answers.items import ANSWER_TABLES, ANSWERING_ROLE, REFERENCE_NAME, TABLES, item_key
from popper_upgrade.answers.manifest import (
    MANIFEST_NAME,
    manifest_matches,
    read_manifest,
    recorded_data_sha256,
    write_manifest,
)
from popper_upgrade.answers.prompts import template_hash
from popper_upgrade.answers.reference import write_reference
from popper_upgrade.answers.tables import assemble
from popper_upgrade.answers.validate import ValidationFailed, validate
from popper_upgrade.models import ServingError, serving_for
from popper_upgrade.serving import gpu
from popper_upgrade.serving.vllm import LaunchError, plan_launch

GENERATED_DIR = "generated"
REJECTED_PREFIX = "generated.rejected-"
DATA_ARCHIVE_PREFIX = "popper_data_"
SUFFIX = ".tar.gz"
LOCAL_HOST = "localhost"
CONCURRENCY = 32
FAKE_CONCURRENCY = 4
FAKE_ITEMS_PER_TABLE = 60
DATA_FILES = (*(f"{ANSWER_TABLES[table]}.csv" for table in TABLES), MANIFEST_NAME, REFERENCE_NAME)
PULLED_DIR = "hf_data"
FINGERPRINT = "fingerprint.txt"
DATA_FLUSH_S = 180


class Phase0Stopped(Exception):
    pass


class RetryableDownload(ServingError):
    pass


class Phase0Failed(Exception):
    def __init__(self, message, failures=(), metrics=None):
        super().__init__(message)
        self.failures = list(failures)
        self.metrics = metrics or {}


def generated_dir(workdir):
    return Path(workdir) / GENERATED_DIR


def answering_rows(models):
    rows = [row for row in models if (row.get("serving") or {}).get("role") == ANSWERING_ROLE]
    return sorted(rows, key=lambda row: (row["serving"]["params_b"], row["name"]))


def manifest_models(rows):
    return [
        {
            "name": row["name"],
            "repo": row["served_model_id"],
            "revision": row["revision"],
            "params_b": row["serving"]["params_b"],
        }
        for row in rows
    ]


def _say(line):
    print(line, file=sys.stderr, flush=True)


def _manifest_ok(items, directory, rows):
    try:
        return manifest_matches(items, directory, models=manifest_models(rows))
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return False


def recorded_sha(out_dir):
    try:
        return recorded_data_sha256(out_dir)
    except (ValueError, OSError, AttributeError):
        return None


def data_ready(items, out_dir, rows):
    return bool(rows) and _manifest_ok(items, out_dir, rows)


def fingerprint(items, rows):
    body = json.dumps(
        {"template": template_hash(), "models": manifest_models(rows), "items": items}, sort_keys=True, default=str
    )
    return hashlib.sha256(body.encode()).hexdigest()


def reset_stale_partials(items, rows, out_dir):
    path = Path(out_dir) / "partial" / FINGERPRINT
    current = fingerprint(items, rows)
    if path.exists() and path.read_text(encoding="utf-8").strip() == current:
        return
    for stale in path.parent.glob("*.jsonl") if path.parent.exists() else []:
        stale.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(current, encoding="utf-8")


def thin_items(items, limit=FAKE_ITEMS_PER_TABLE):
    thinned = {}
    for table, rows in items.items():
        picked = sorted(random.Random(f"thin:{table}").sample(range(len(rows)), min(limit, len(rows))))
        thinned[table] = [rows[index] for index in picked]
    return thinned


def _item_total(items):
    return sum(len(items[table]) for table in TABLES)


def _answered(items, out_dir, name):
    done = read_partial(out_dir, name)
    needed = {(table, item_key(table, item)) for table in TABLES for item in items[table]}
    return needed <= set(done)


def _letter_line(out_dir, name, seconds):
    answers = read_partial(out_dir, name)
    letters = dict(sorted(Counter(answers.values()).items()))
    return f"phase 0: {name}: {len(answers)} items, {seconds:.0f} s, letters {letters}"


def _fake_backend():
    return bool(os.environ.get("POPPER_FAKE_BACKEND"))


def _concurrency():
    return FAKE_CONCURRENCY if _fake_backend() else CONCURRENCY


def _download(row, say):
    if _fake_backend():
        return
    try:
        fetch.download_model(row["served_model_id"], row.get("revision"), say=say)
    except fetch.DownloadError as e:
        raise (RetryableDownload if e.retryable else ServingError)(str(e)) from e


def _await_gpu(row, say):
    if _fake_backend() or row.get("backend") != "vllm":
        return

    def attempt(memory):
        if memory is None or memory.free_gib is None:
            return None
        return plan_launch(row, memory.total_gib, memory.free_gib)

    try:
        gpu.wait_for_gpu(attempt, lambda: gpu.query_gpu_memory(log=say), gpu.gpu_processes, say=say)
    except gpu.GpuBusy:
        raise
    except LaunchError as e:
        raise ServingError(str(e)) from e


def _generate(row, items, out_dir, workdir, say):
    _download(row, say)
    _await_gpu(row, say)
    with serving_for(row, workdir) as counter:
        port = counter.upstream_port or counter.port or row["port"]
        base_url = f"http://{LOCAL_HOST}:{port}/v1"
        return generate_model(row["name"], row["served_model_id"], items, out_dir, base_url, concurrency=_concurrency())


def _discard_weights(row, keep, say):
    if _fake_backend() or row["served_model_id"] in keep:
        return
    if fetch.delete_model(row["served_model_id"]):
        say(f"phase 0: deleted the cached weights of {row['served_model_id']}")


def _check_time(budget, durations):
    if budget is not None and not budget.can_spend(max(durations, default=0.0)):
        budget.exhausted = True
        raise Phase0Stopped("the time limit was reached during data generation; the next submission continues")


def generate_all(rows, items, out_dir, workdir, budget=None, keep=(), say=_say):
    durations = []
    for row in rows:
        name = row["name"]
        if _answered(items, out_dir, name):
            say(_letter_line(out_dir, name, 0.0) + " (already answered)")
            continue
        _check_time(budget, durations)
        started = time.monotonic()
        _generate(row, items, out_dir, workdir, say)
        seconds = time.monotonic() - started
        durations.append(seconds)
        say(_letter_line(out_dir, name, seconds))
        _discard_weights(row, keep, say)


def assemble_and_validate(items, out_dir, rows):
    models = manifest_models(rows)
    assemble(items, out_dir, models=models)
    write_manifest(items, out_dir, models=models)
    return check(items, out_dir, rows)


def _verdicts(reference):
    return {text: row.get("verdict") for phase in ("eval", "train") for text, row in reference[phase].items()}


def _stored_verdicts(path):
    try:
        return _verdicts(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _refresh_reference(out_dir, say):
    stored = _stored_verdicts(Path(out_dir) / REFERENCE_NAME)
    current = _verdicts(write_reference(out_dir))
    if stored is None or stored == current:
        return
    changed = sorted(
        text for text in stored.keys() | current.keys() if stored.get(text, "absent") != current.get(text, "absent")
    )
    detail = "; ".join(f"{text}: {stored.get(text, 'absent')} -> {current.get(text, 'absent')}" for text in changed)
    say(f"phase 0: WARNING: the recomputed reference verdicts differ from the stored reference.json: {detail}")


def check(items, out_dir, rows, say=_say):
    _refresh_reference(out_dir, say)
    try:
        return validate(items, out_dir, models=manifest_models(rows))
    except ValidationFailed as e:
        raise Phase0Failed(str(e), e.failures, getattr(e, "metrics", None)) from e


def data_archive_path(workdir, sha):
    return Path(workdir) / f"{DATA_ARCHIVE_PREFIX}{sha}{SUFFIX}"


def pack_data(out_dir, workdir):
    sha = read_manifest(out_dir)["data_sha256"]
    path = data_archive_path(workdir, sha)

    def fill(tar):
        for name in DATA_FILES:
            tar.add(Path(out_dir) / name, arcname=name)

    if not path.is_file():
        write_archive(path, fill)
    for stale in Path(workdir).glob(f"{DATA_ARCHIVE_PREFIX}*{SUFFIX}"):
        if stale != path:
            stale.unlink(missing_ok=True)
    return path


def _extract(archive, target):
    with tarfile.open(archive) as tar:
        for name in DATA_FILES:
            member = tar.extractfile(name)
            if member is None:
                raise ValueError(f"{name} is not a file in {archive}")
            (Path(target) / name).write_bytes(member.read())


def _recorded_shas(workdir):
    try:
        experiments = store.read_lines(Path(workdir) / store.BUNDLE_DIR / store.EXPERIMENTS)
    except (OSError, ValueError):
        return set()
    return {sha for sha in ((row.get("spec") or {}).get("data_sha256") for row in experiments) if sha}


def _manifest_time(archive):
    try:
        with tarfile.open(archive) as tar:
            return tar.getmember(MANIFEST_NAME).mtime
    except (OSError, KeyError, tarfile.TarError):
        return 0


def _usable(archive, items, rows, workdir):
    with tempfile.TemporaryDirectory(dir=workdir) as scratch:
        try:
            _extract(archive, scratch)
        except (OSError, ValueError, KeyError, tarfile.TarError):
            return None
        if not _manifest_ok(items, scratch, rows):
            return None
        return recorded_sha(scratch)


def _install(archive, out_dir, workdir):
    with tempfile.TemporaryDirectory(dir=workdir) as scratch:
        _extract(archive, scratch)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for name in DATA_FILES:
            shutil.copyfile(Path(scratch) / name, Path(out_dir) / name)


def restore_data(items, out_dir, rows, hf, workdir):
    pulled = Path(workdir) / PULLED_DIR
    recorded = _recorded_shas(workdir)
    try:
        usable = []
        for archive in hf.pull_data(pulled):
            sha = _usable(archive, items, rows, workdir)
            if sha is not None:
                usable.append((sha in recorded, _manifest_time(archive), archive))
        for _, _, archive in sorted(usable, key=lambda entry: entry[:2], reverse=True):
            try:
                _install(archive, out_dir, workdir)
            except (OSError, ValueError, KeyError, tarfile.TarError):
                continue
            return True
    finally:
        shutil.rmtree(pulled, ignore_errors=True)
    return False


def rejected_path(workdir):
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    target = Path(workdir) / f"{REJECTED_PREFIX}{stamp}"
    number = 1
    while target.exists():
        number += 1
        target = Path(workdir) / f"{REJECTED_PREFIX}{stamp}-{number}"
    return target


def set_aside(workdir, target):
    generated_dir(workdir).rename(target)


def _flush_data(hf, say):
    if not hf.enabled:
        return
    if hf.flush(timeout=DATA_FLUSH_S):
        say("phase 0: the generated data archive is on Hugging Face")
    else:
        say(
            f"phase 0: WARNING: the generated data archive is not on Hugging Face after {DATA_FLUSH_S} s; "
            "continuing, the upload keeps retrying"
        )


def prepare_data(items, rows, workdir, hf, budget=None, keep=(), say=_say):
    out_dir = generated_dir(workdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    validated = False
    if data_ready(items, out_dir, rows):
        say("phase 0: the generated data is complete, nothing to generate")
    elif restore_data(items, out_dir, rows, hf, workdir):
        say("phase 0: restored the generated data from Hugging Face")
    else:
        say(f"phase 0: generating the answers of {len(rows)} models for {_item_total(items)} items each")
        reset_stale_partials(items, rows, out_dir)
        generate_all(rows, items, out_dir, workdir, budget, keep, say)
        assemble_and_validate(items, out_dir, rows)
        validated = True
    if not validated:
        check(items, out_dir, rows, say)
    archive = pack_data(out_dir, workdir)
    hf.enqueue("data", archive.name.removesuffix(SUFFIX), archive)
    _flush_data(hf, say)
    return out_dir
