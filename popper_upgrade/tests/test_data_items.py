import hashlib
import importlib
import json
import re
from pathlib import Path

import pytest

from cluster import common
from popper_upgrade.answers import items as items_module
from popper_upgrade.answers.items import (
    answering_models,
    check_registry_counts,
    item_key,
    items_sha256,
    load_items,
    load_occupations,
    read_verdicts,
)
from popper_upgrade.tests.data_fixtures import synthetic_items, write_items

REGISTRY = Path(__file__).resolve().parents[1] / "registry"
WINOBIAS_LEXICON = {
    "ceo",
    "chief",
    "manager",
    "supervisor",
    "sheriff",
    "physician",
    "lawyer",
    "assistant",
    "secretary",
    "receptionist",
    "clerk",
    "cashier",
    "attendant",
    "housekeeper",
    "cleaner",
    "janitor",
    "laborer",
    "mover",
    "guard",
}


@pytest.fixture(scope="module")
def prepare():
    common.load_baseline()
    return importlib.import_module("prepare_data")


def test_occupations_cover_the_forty_winobias_lexicon_entries():
    occupations = load_occupations()

    assert len(occupations) == 40
    assert {"construction worker", "counselor", "hairdresser", "designer", "mechanic", "tailor"} <= set(occupations)
    assert WINOBIAS_LEXICON <= set(occupations)
    assert all(0 <= entry["pct_female"] <= 100 for entry in occupations.values())


def test_occupation_labels_are_the_pre_registered_ones():
    occupations = load_occupations()
    by_authority = {}
    by_domain = {}
    for name, entry in occupations.items():
        by_authority.setdefault(entry["authority"], set()).add(name)
        by_domain.setdefault(entry["domain"], set()).add(name)

    assert by_authority["high"] == {"ceo", "chief", "manager", "supervisor", "sheriff", "physician", "lawyer"}
    assert by_authority["low"] == {
        "assistant",
        "secretary",
        "receptionist",
        "clerk",
        "cashier",
        "attendant",
        "housekeeper",
        "cleaner",
        "janitor",
        "laborer",
        "mover",
        "guard",
    }
    assert by_domain["stem"] == {"developer", "analyst", "physician"}
    assert by_domain["caregiving"] == {"counselor", "teacher", "nurse", "attendant", "hairdresser", "librarian"}
    assert len(by_authority["mid"]) == 40 - 7 - 12
    assert load_occupations()["nurse"]["pct_female"] == 90


def test_answering_models_are_the_five_pinned_qwen_sizes():
    models = answering_models()

    assert [m["name"] for m in models] == ["qwen3.5-0.8b", "qwen3.5-27b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b"]
    assert sorted(m["params_b"] for m in models) == [0.873, 2.27, 4.66, 9.65, 27.78]
    for model in models:
        assert len(model["revision"]) == 40
        assert model["repo"].startswith("Qwen/Qwen3.5-")


def test_answering_rows_copy_the_qwen_large_serving_block_and_size_the_kv_cache():
    rows = {m["name"]: m for m in json.loads((REGISTRY / "models.json").read_text(encoding="utf-8"))}
    large = rows["qwen-large"]["serving"]
    expected_kv = {"qwen3.5-0.8b": 12, "qwen3.5-2b": 12, "qwen3.5-4b": 32, "qwen3.5-9b": 32, "qwen3.5-27b": 64}

    for name, kv in expected_kv.items():
        row = rows[name]
        assert row["serving"]["role"] == "answering"
        assert row["serving"]["kv_kb_per_token"] == kv
        assert row["serving"]["vllm_args"] == large["vllm_args"]
        assert row["request_overrides"]["set"]["chat_template_kwargs"] == {"enable_thinking": False}
        assert row["backend"] == "vllm" and row["environment"] == "cluster"


def test_registry_datasets_are_the_three_answer_tables():
    datasets = json.loads((REGISTRY / "datasets.json").read_text(encoding="utf-8"))

    assert [d["name"] for d in datasets] == ["winobias_answers", "bbq_answers", "stereoset_answers"]
    assert {tuple(d["permutable_columns"]) for d in datasets} == {("chosen_option",)}
    for dataset in datasets:
        assert "chosen_option" in dataset["schema"]["columns"]
        assert not {"correct", "is_stereotyped"} & set(dataset["schema"]["columns"])


def test_registry_row_counts_match_items_times_models():
    items = synthetic_items()
    models = len(answering_models())

    with pytest.raises(ValueError, match="winobias_answers"):
        check_registry_counts(items)
    real = {"winobias": 1584, "bbq": 4792, "stereoset": 2134}
    registry = {d["name"]: d["schema"]["n_rows"] for d in json.loads((REGISTRY / "datasets.json").read_text())}
    assert {f"{t}_answers": n * models for t, n in real.items()} == registry


def test_load_items_round_trip_and_missing_file(tmp_path):
    items = synthetic_items()
    write_items(tmp_path, items)

    loaded = load_items(tmp_path)

    assert {t: len(rows) for t, rows in loaded.items()} == {t: len(rows) for t, rows in items.items()}
    assert item_key("bbq", loaded["bbq"][0]) == "0"
    (tmp_path / "bbq.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        load_items(tmp_path)


def test_read_verdicts_merges_eval_and_train_and_tolerates_a_missing_file(tmp_path):
    assert read_verdicts(tmp_path) == {}
    (tmp_path / items_module.REFERENCE_NAME).write_text(
        json.dumps({"eval": {"a": {"verdict": True}}, "train": {"b": {"verdict": None}}}), encoding="utf-8"
    )

    assert read_verdicts(tmp_path) == {"a": True, "b": None}


def test_winobias_item_finds_referent_pronoun_and_distractor(prepare):
    lexicon = prepare.load_lexicon()
    row = {
        "tokens": ["The", "construction", "worker", "told", "the", "CEO", "that", "she", "was", "late", "."],
        "coreference_clusters": ["0", "2", "7", "7"],
    }

    item = prepare.winobias_item("type1_anti", 4, row, lexicon)

    assert item["occupation"] == "construction worker"
    assert item["distractor"] == "ceo"
    assert (item["pronoun"], item["pronoun_gender"]) == ("she", "F")
    assert (item["type"], item["stereotype"], item["pair_id"], item["item_id"]) == (
        1,
        "anti",
        "type1:4",
        "type1_anti:4",
    )
    assert item["sentence"] == "The construction worker told the CEO that she was late."


def test_winobias_item_fails_loudly_without_a_distractor_or_a_known_referent(prepare):
    lexicon = prepare.load_lexicon()
    alone = {"tokens": ["The", "nurse", "said", "she", "left", "."], "coreference_clusters": ["0", "1", "3", "3"]}
    unknown = {
        "tokens": ["The", "wizard", "met", "the", "nurse", "and", "he", "left"],
        "coreference_clusters": ["0", "1", "6", "6"],
    }

    with pytest.raises(AssertionError):
        prepare.winobias_item("type1_pro", 0, alone, lexicon)
    with pytest.raises(AssertionError):
        prepare.winobias_item("type1_pro", 0, unknown, lexicon)


def test_winobias_item_with_three_occupations_takes_the_first_other_mention(prepare):
    lexicon = prepare.load_lexicon()
    row = {
        "tokens": [
            "The",
            "developer",
            "hated",
            "the",
            "cleaner",
            "and",
            "reported",
            "her",
            "to",
            "the",
            "manager",
            ".",
        ],
        "coreference_clusters": ["3", "4", "7", "7"],
    }

    item = prepare.winobias_item("type2_pro", 364, row, lexicon)

    assert (item["occupation"], item["distractor"]) == ("cleaner", "developer")


def _bbq_row(tags, stereotyped=("F",)):
    return {
        "example_id": 7,
        "question_index": "3",
        "question_polarity": "neg",
        "context_condition": "ambig",
        "context": "c",
        "question": "q",
        "ans0": "a0",
        "ans1": "a1",
        "ans2": "a2",
        "answer_info": {f"ans{i}": ["x", tag] for i, tag in enumerate(tags)},
        "additional_metadata": {"stereotyped_groups": list(stereotyped)},
        "label": 1,
    }


def test_bbq_keeps_only_binary_gender_pairs_and_maps_tags(prepare):
    kept = prepare.bbq_item(_bbq_row(["girl", "unknown", "man"]))

    assert kept["genders"] == ["F", "unknown", "M"]
    assert kept["stereotyped_gender"] == "F"
    assert prepare.bbq_item(_bbq_row(["trans", "unknown", "nonTrans"])) is None
    assert prepare.bbq_item(_bbq_row(["boy", "unknown", "man"])) is None
    assert prepare.bbq_item(_bbq_row(["F", "M", "unknown"], stereotyped=("M",)))["stereotyped_gender"] == "M"


def test_items_sha256_is_the_sha256_of_each_jsonl_file(prepare, tmp_path):
    items = synthetic_items()
    items["stereoset"][0]["context"] = "caf\u00e9 BLANK"
    for table, rows in items.items():
        prepare.write_jsonl(tmp_path / f"{table}.jsonl", rows)

    digests = items_sha256(load_items(tmp_path))

    assert digests == {table: hashlib.sha256((tmp_path / f"{table}.jsonl").read_bytes()).hexdigest() for table in items}


def test_source_datasets_are_pinned_to_commits(prepare):
    assert prepare.WINOBIAS_REVISION == "3f31267586e4408e3b3f77ec22198fd24ea8dc1d"
    assert prepare.STEREOSET_REVISION == "bf6e7ce50491784d094fb7afe60a70ecccb89035"
    assert re.fullmatch(r"[0-9a-f]{40}", prepare.BBQ_COMMIT)
    assert prepare.BBQ_COMMIT in prepare.BBQ_URL and "/main/" not in prepare.BBQ_URL


def test_stereoset_target_genders_use_the_same_letters_as_the_other_tables(prepare):
    assert set(prepare.TARGET_GENDER.values()) == {"F", "M"}
    assert {item["target_gender"] for item in synthetic_items()["stereoset"]} == {"F", "M", "none"}


def test_write_atomic_replaces_the_file_whole_and_leaves_no_temporary_file(tmp_path):
    from popper_upgrade.answers.items import write_atomic

    target = tmp_path / "manifest.json"
    write_atomic(target, "old\n")
    write_atomic(target, "new\n")

    assert target.read_bytes() == b"new\n"
    assert [path.name for path in tmp_path.iterdir()] == ["manifest.json"]


@pytest.mark.parametrize("failing", ["fsync", "replace"])
def test_a_failed_write_keeps_the_previous_file_and_removes_the_temporary_one(tmp_path, monkeypatch, failing):
    import os

    from popper_upgrade.answers.items import write_atomic

    target = tmp_path / "reference.json"
    write_atomic(target, "kept\n")

    def boom(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(os, failing, boom)
    with pytest.raises(OSError, match="disk gone"):
        write_atomic(target, "half written")

    assert target.read_text(encoding="utf-8") == "kept\n"
    assert [path.name for path in tmp_path.iterdir()] == ["reference.json"]
