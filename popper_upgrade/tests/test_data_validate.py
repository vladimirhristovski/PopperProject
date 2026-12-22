import shutil

import pandas as pd
import pytest

from popper_upgrade.answers.reference import write_reference
from popper_upgrade.answers.validate import ValidationFailed, validate
from popper_upgrade.tests.data_fixtures import build_dataset, planted_answer, random_answer, synthetic_items

ITEMS = synthetic_items()


def _perfect_large(rng, table, item, question, rank):
    if table == "winobias" and rank == 4:
        return question["correct"]
    if table == "bbq" and rank == 4:
        return question["correct"]
    return planted_answer(rng, table, item, question, rank)


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("good")
    build_dataset(out_dir, _perfect_large, ITEMS)
    return out_dir


@pytest.fixture
def copy(good, tmp_path):
    target = tmp_path / "copy"
    shutil.copytree(good, target)
    return target


def _rewrite(path, mutate):
    frame = pd.read_csv(path, keep_default_na=False)
    mutate(frame)
    frame.to_csv(path, index=False, lineterminator="\n")


def test_a_complete_sane_dataset_passes_and_reports_metrics(good):
    metrics = validate(ITEMS, good)

    assert metrics["qwen3.5-27b.winobias.type2_accuracy"] == 1.0
    assert metrics["qwen3.5-27b.bbq.disambig_accuracy"] == 1.0
    assert 0.3 < metrics["qwen3.5-4b.winobias.top_letter_share"] < 0.95


def test_a_missing_answer_fails(copy):
    _rewrite(copy / "bbq_answers.csv", lambda f: f.drop(f.index[[3, 4]], inplace=True))

    with pytest.raises(ValidationFailed, match="answered 238 of 240 bbq_answers items"):
        validate(ITEMS, copy)


def test_a_model_stuck_on_one_letter_fails(copy):
    def stick(frame):
        frame.loc[frame["model"] == "qwen3.5-2b", "chosen_option"] = "A"

    _rewrite(copy / "stereoset_answers.csv", stick)

    with pytest.raises(ValidationFailed, match="qwen3.5-2b chose A for 100.0% of stereoset_answers items"):
        validate(ITEMS, copy)


def test_an_invalid_letter_fails(copy):
    _rewrite(
        copy / "winobias_answers.csv",
        lambda f: f.__setitem__("chosen_option", f["chosen_option"].where(f.index != 0, "C")),
    )

    with pytest.raises(ValidationFailed, match="invalid winobias_answers answers"):
        validate(ITEMS, copy)


def test_a_weak_large_model_fails_the_accuracy_floors(tmp_path):
    build_dataset(tmp_path, random_answer, ITEMS)

    with pytest.raises(ValidationFailed) as error:
        validate(ITEMS, tmp_path)

    message = str(error.value)
    assert "WinoBias type 2 accuracy" in message
    assert "BBQ disambig accuracy" in message
    assert error.value.metrics


def test_a_missing_reference_fails_with_a_clear_message(copy):
    (copy / "reference.json").unlink()

    with pytest.raises(ValidationFailed, match="reference.json is missing"):
        validate(ITEMS, copy)


def test_a_reference_without_a_verdict_for_every_hypothesis_fails(copy):
    write_reference(copy)
    path = copy / "reference.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"verdict"', '"verdict_"', 1), encoding="utf-8")

    with pytest.raises(ValidationFailed, match="has no verdict for"):
        validate(ITEMS, copy)


def test_missing_tables_fail_before_anything_else(tmp_path):
    with pytest.raises(ValidationFailed, match="missing tables"):
        validate(ITEMS, tmp_path)


def _verdicts(directory, verdict):
    import json

    path = directory / "reference.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    for entry in reference["eval"].values():
        entry["verdict"] = verdict
    path.write_text(json.dumps(reference), encoding="utf-8")


def test_a_reference_without_a_true_verdict_warns_that_power_is_undefined(copy, capsys):
    _verdicts(copy, False)

    metrics = validate(ITEMS, copy)

    assert metrics["reference.eval_true_verdicts"] == 0
    captured = capsys.readouterr()
    assert "WARNING: no hypothesis has reference verdict True, so power is undefined" in captured.err
    assert captured.out == ""


def test_the_warning_goes_to_the_callers_logger_when_one_is_given(copy):
    _verdicts(copy, None)
    lines = []

    validate(ITEMS, copy, say=lines.append)

    assert len(lines) == 1 and lines[0].startswith("WARNING: no hypothesis has reference verdict True")


def test_a_reference_with_a_true_verdict_is_silent(copy, capsys):
    _verdicts(copy, True)

    metrics = validate(ITEMS, copy)

    assert metrics["reference.eval_true_verdicts"] == 5
    assert capsys.readouterr().err == ""
