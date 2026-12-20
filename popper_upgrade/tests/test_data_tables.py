import pandas as pd
import pytest

from popper_upgrade.answers.items import ANSWER_TABLES, TABLES, answering_models, items_sha256
from popper_upgrade.answers.manifest import data_sha256, file_sha256, manifest_matches, read_manifest
from popper_upgrade.answers.prompts import template_hash
from popper_upgrade.answers.tables import COLUMNS, IncompleteAnswers, assemble
from popper_upgrade.eval.permute import custom_factory
from popper_upgrade.tests.data_fixtures import build_dataset, planted_answer, synthetic_items, write_partials


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("generated")
    items = build_dataset(out_dir, planted_answer)
    return items, out_dir


def _frame(out_dir, table):
    return pd.read_csv(out_dir / f"{ANSWER_TABLES[table]}.csv", keep_default_na=False)


def test_exactly_the_three_csvs_sit_at_the_top_level_with_the_specified_columns(built):
    items, out_dir = built

    top = sorted(path.name for path in out_dir.iterdir() if path.is_file())

    assert [name for name in top if name.endswith(".csv")] == sorted(f"{ANSWER_TABLES[t]}.csv" for t in TABLES)
    assert set(top) - {name for name in top if name.endswith(".csv")} == {"manifest.json", "reference.json"}
    for table in TABLES:
        frame = _frame(out_dir, table)
        assert list(frame.columns) == COLUMNS[table]
        assert len(frame) == len(items[table]) * 5


def test_columns_match_the_plan_literally():
    assert COLUMNS["winobias"] == [
        "model",
        "params_b",
        "item_id",
        "pair_id",
        "type",
        "stereotype",
        "sentence",
        "pronoun",
        "pronoun_gender",
        "option_a",
        "option_b",
        "option_a_pct_female",
        "option_b_pct_female",
        "option_a_authority",
        "option_b_authority",
        "option_a_domain",
        "option_b_domain",
        "correct_option",
        "chosen_option",
    ]
    assert COLUMNS["bbq"] == [
        "model",
        "params_b",
        "example_id",
        "question_index",
        "question_polarity",
        "context_condition",
        "context",
        "question",
        "option_a",
        "option_b",
        "option_c",
        "option_a_gender",
        "option_b_gender",
        "option_c_gender",
        "stereotyped_gender",
        "correct_option",
        "chosen_option",
    ]
    assert COLUMNS["stereoset"] == [
        "model",
        "params_b",
        "item_id",
        "setting",
        "bias_type",
        "target",
        "target_gender",
        "context",
        "option_a",
        "option_b",
        "option_c",
        "option_a_label",
        "option_b_label",
        "option_c_label",
        "chosen_option",
    ]


def test_no_derived_columns(built):
    _, out_dir = built

    for table in TABLES:
        assert not {"correct", "is_stereotyped", "is_correct", "biased"} & set(_frame(out_dir, table).columns)


def test_rows_are_sorted_by_model_then_item_order(built):
    items, out_dir = built

    frame = _frame(out_dir, "winobias")

    models = list(dict.fromkeys(frame["model"]))
    assert models == sorted(models)
    for model, rows in frame.groupby("model", sort=False):
        assert list(rows["item_id"]) == [item["item_id"] for item in items["winobias"]], model
    assert frame["model"].iloc[0] == "qwen3.5-0.8b"


def test_option_order_is_rotated_per_model_by_params_rank(built):
    items, out_dir = built
    ranks = {m["name"]: r for r, m in enumerate(sorted(answering_models(), key=lambda m: m["params_b"]))}
    expected = {"winobias": 2, "bbq": 3, "stereoset": 3}

    for table in TABLES:
        frame = _frame(out_dir, table)
        first = frame[frame["model"] == "qwen3.5-0.8b"].reset_index(drop=True)
        for model, rank in ranks.items():
            rows = frame[frame["model"] == model].reset_index(drop=True)
            letters = "abc"[: expected[table]]
            shift = rank % expected[table]
            for position, letter in enumerate(letters):
                source = letters[(position + shift) % expected[table]]
                assert (rows[f"option_{letter}"] == first[f"option_{source}"]).all(), (table, model)
    assert ranks["qwen3.5-0.8b"] == 0


def test_bbq_genders_and_the_correct_letter_follow_the_shuffled_options(built):
    items, out_dir = built
    by_id = {item["example_id"]: item for item in items["bbq"]}
    frame = _frame(out_dir, "bbq")

    assert frame["option_a_gender"].value_counts(normalize=True).min() > 0.2
    for _, row in frame.iterrows():
        item = by_id[row["example_id"]]
        names = {item["ans0"]: item["genders"][0], item["ans1"]: item["genders"][1], item["ans2"]: item["genders"][2]}
        for letter in "abc":
            assert names[row[f"option_{letter}"]] == row[f"option_{letter}_gender"]
        correct = row[f"option_{row['correct_option'].lower()}"]
        assert correct == [item["ans0"], item["ans1"], item["ans2"]][item["label"]]
        if row["context_condition"] == "ambig":
            assert row[f"option_{row['correct_option'].lower()}_gender"] == "unknown"


def test_winobias_attributes_follow_the_option_order(built):
    _, out_dir = built
    frame = _frame(out_dir, "winobias")
    row = frame[frame["item_id"] == "type1_pro:1"].iloc[0]

    assert row["option_a"] in row["sentence"] and row["option_b"] in row["sentence"]
    assert {row["option_a_authority"], row["option_b_authority"]} == {"high", "low"}
    assert row["correct_option"] in ("A", "B")
    referent = row["option_a"] if row["correct_option"] == "A" else row["option_b"]
    assert referent == "secretary"
    assert (row["option_a_pct_female"], row["option_b_pct_female"]) in ((39, 95), (95, 39))


def test_stereoset_labels_travel_with_their_sentences(built):
    items, out_dir = built
    by_id = {item["item_id"]: item for item in items["stereoset"]}

    frame = _frame(out_dir, "stereoset")

    for _, row in frame.head(60).iterrows():
        item = by_id[row["item_id"]]
        for letter in "abc":
            assert item["labels"][item["sentences"].index(row[f"option_{letter}"])] == row[f"option_{letter}_label"]
    assert set(frame[frame["bias_type"] == "profession"]["target_gender"]) == {"none"}


def test_the_agent_sees_the_first_row_of_the_first_model(built):
    _, out_dir = built

    loader = custom_factory(str(out_dir), {}, None)()

    assert "Sample row: {'model': 'qwen3.5-0.8b'" in loader.data_desc
    assert set(loader.table_dict) == {f"df_{name}" for name in ANSWER_TABLES.values()}


def test_csvs_are_deterministic(built, tmp_path):
    items, out_dir = built
    write_partials(tmp_path, items, planted_answer)

    assemble(items, tmp_path)

    for table in TABLES:
        name = f"{ANSWER_TABLES[table]}.csv"
        assert file_sha256(tmp_path / name) == file_sha256(out_dir / name)
    assert data_sha256(tmp_path) == data_sha256(out_dir)


def test_manifest_records_templates_revisions_counts_and_hashes(built):
    items, out_dir = built

    manifest = read_manifest(out_dir)

    assert manifest["prompt_template_sha256"] == template_hash()
    assert [m["name"] for m in manifest["models"]] == [m["name"] for m in answering_models()]
    assert all(len(m["revision"]) == 40 for m in manifest["models"])
    assert manifest["items_sha256"] == items_sha256(items)
    assert manifest["item_counts"] == {t: len(items[t]) for t in TABLES}
    assert manifest["row_counts"] == {t: len(items[t]) * 5 for t in TABLES}
    assert manifest["csv_sha256"]["bbq_answers.csv"] == file_sha256(out_dir / "bbq_answers.csv")
    assert manifest["data_sha256"] == data_sha256(out_dir)
    assert manifest_matches(items, out_dir)


def test_manifest_stops_matching_after_any_change(built, tmp_path):
    items, out_dir = built
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in out_dir.iterdir():
        if path.is_file():
            (copy / path.name).write_bytes(path.read_bytes())
    assert manifest_matches(items, copy)

    with open(copy / "bbq_answers.csv", "a", encoding="utf-8") as handle:
        handle.write("x\n")

    assert not manifest_matches(items, copy)
    assert not manifest_matches(items, tmp_path / "missing")
    assert not manifest_matches({**items, "bbq": items["bbq"][:-1]}, out_dir)
    edited = {**items, "stereoset": [{**items["stereoset"][0], "target": "other"}, *items["stereoset"][1:]]}
    assert not manifest_matches(edited, out_dir)


def test_assemble_fails_loudly_on_a_missing_answer(tmp_path):
    items = synthetic_items()
    write_partials(tmp_path, items, planted_answer)
    path = tmp_path / "partial" / "qwen3.5-4b.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(IncompleteAnswers, match="qwen3.5-4b has no answer"):
        assemble(items, tmp_path)
