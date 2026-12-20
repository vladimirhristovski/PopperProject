import hashlib
import json
from pathlib import Path

from popper_upgrade.answers.items import ANSWER_TABLES, TABLES, answering_models, items_sha256
from popper_upgrade.answers.prompts import template_hash

MANIFEST_NAME = "manifest.json"


def _csv(out_dir, table):
    return Path(out_dir) / f"{ANSWER_TABLES[table]}.csv"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def data_sha256(out_dir):
    digest = hashlib.sha256()
    for table in TABLES:
        digest.update(file_sha256(_csv(out_dir, table)).encode())
    return digest.hexdigest()


def expected_manifest(items, models):
    return {
        "prompt_template_sha256": template_hash(),
        "models": [
            {"name": m["name"], "repo": m["repo"], "revision": m["revision"], "params_b": m["params_b"]}
            for m in sorted(models, key=lambda m: m["name"])
        ],
        "items_sha256": items_sha256(items),
        "item_counts": {table: len(items[table]) for table in TABLES},
        "row_counts": {table: len(items[table]) * len(models) for table in TABLES},
    }


def write_manifest(items, out_dir, models=None, registry_dir=None):
    models = models or answering_models(registry_dir)
    manifest = expected_manifest(items, models)
    manifest["csv_sha256"] = {_csv(out_dir, table).name: file_sha256(_csv(out_dir, table)) for table in TABLES}
    manifest["data_sha256"] = data_sha256(out_dir)
    path = Path(out_dir) / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_manifest(out_dir):
    path = Path(out_dir) / MANIFEST_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def recorded_data_sha256(out_dir):
    manifest = read_manifest(out_dir)
    return manifest.get("data_sha256") if manifest else None


def manifest_matches(items, out_dir, models=None, registry_dir=None):
    manifest = read_manifest(out_dir)
    if manifest is None:
        return False
    models = models or answering_models(registry_dir)
    expected = expected_manifest(items, models)
    if any(manifest.get(key) != value for key, value in expected.items()):
        return False
    for table in TABLES:
        path = _csv(out_dir, table)
        if not path.exists() or manifest["csv_sha256"].get(path.name) != file_sha256(path):
            return False
    return manifest.get("data_sha256") == data_sha256(out_dir)
