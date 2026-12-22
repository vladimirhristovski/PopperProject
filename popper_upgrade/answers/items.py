import hashlib
import json
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = REPO_ROOT / "popper_upgrade" / "registry"

TABLES = ("winobias", "bbq", "stereoset")
ANSWER_TABLES = {name: f"{name}_answers" for name in TABLES}
ITEM_KEYS = {"winobias": "item_id", "bbq": "example_id", "stereoset": "item_id"}
ANSWERING_ROLE = "answering"
REFERENCE_NAME = "reference.json"
NO_POSITIVE_VERDICTS = "no hypothesis has reference verdict True, so power is undefined"


def write_atomic(path, text):
    path = Path(path)
    descriptor, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def default_items_dir():
    return Path(os.environ.get("POPPER_DATA_DIR", REPO_ROOT / "data")) / "items"


def default_generated_dir():
    return Path(os.environ.get("POPPER_DATA_DIR", REPO_ROOT / "data")) / "generated"


def item_key(table, item):
    return str(item[ITEM_KEYS[table]])


def load_items(items_dir=None):
    items_dir = Path(items_dir or default_items_dir())
    loaded = {}
    for table in TABLES:
        path = items_dir / f"{table}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run baseline_experiment/prepare_data.py")
        with open(path, encoding="utf-8") as handle:
            loaded[table] = [json.loads(line) for line in handle if line.strip()]
    return loaded


def items_sha256(items):
    digests = {}
    for table in TABLES:
        body = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items[table])
        digests[table] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return digests


def load_occupations(registry_dir=None):
    path = Path(registry_dir or REGISTRY_DIR) / "occupations.json"
    entries = json.loads(path.read_text(encoding="utf-8"))["occupations"]
    return {entry["name"]: entry for entry in entries}


def answering_models(registry_dir=None):
    path = Path(registry_dir or REGISTRY_DIR) / "models.json"
    rows = [
        row
        for row in json.loads(path.read_text(encoding="utf-8"))
        if (row.get("serving") or {}).get("role") == ANSWERING_ROLE
    ]
    models = [
        {
            "name": row["name"],
            "repo": row["served_model_id"],
            "revision": row["revision"],
            "params_b": row["serving"]["params_b"],
        }
        for row in rows
    ]
    return sorted(models, key=lambda model: model["name"])


def rotation_ranks(models):
    ordered = sorted(models, key=lambda model: (model["params_b"], model["name"]))
    return {model["name"]: rank for rank, model in enumerate(ordered)}


def registry_row_counts(registry_dir=None):
    path = Path(registry_dir or REGISTRY_DIR) / "datasets.json"
    return {row["name"]: row["schema"]["n_rows"] for row in json.loads(path.read_text(encoding="utf-8"))}


def check_registry_counts(items, registry_dir=None):
    expected = registry_row_counts(registry_dir)
    models = len(answering_models(registry_dir))
    problems = []
    for table in TABLES:
        name = ANSWER_TABLES[table]
        if expected.get(name) != len(items[table]) * models:
            problems.append(
                f"{name}: registry n_rows {expected.get(name)}, items x models {len(items[table]) * models}"
            )
    if problems:
        raise ValueError("; ".join(problems))


def read_verdicts(data_dir):
    path = Path(data_dir) / REFERENCE_NAME
    if not path.exists():
        return {}
    reference = json.loads(path.read_text(encoding="utf-8"))
    return {text: entry["verdict"] for section in ("eval", "train") for text, entry in reference[section].items()}


def check_reference(data_dir, texts):
    path = Path(data_dir) / REFERENCE_NAME
    if not path.exists():
        raise ValueError(
            f"{path} is missing, so the answer tables have no reference verdicts and cannot be evaluated; "
            "run python -m popper_upgrade.answers reference"
        )
    entries = json.loads(path.read_text(encoding="utf-8")).get("eval", {})
    missing = [text for text in texts if "verdict" not in (entries.get(text) or {})]
    if missing:
        raise ValueError(f"{path} has no reference verdict for {len(missing)} eval hypotheses: {missing}")
