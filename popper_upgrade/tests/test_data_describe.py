import pandas as pd
import pytest

from popper_upgrade.answers.describe import describe_tables
from popper_upgrade.answers.items import ANSWER_TABLES
from popper_upgrade.tests.data_fixtures import build_dataset, planted_answer


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("described")
    build_dataset(out_dir, planted_answer)
    return {name: pd.read_csv(out_dir / f"{name}.csv", keep_default_na=False) for name in ANSWER_TABLES.values()}


def test_the_row_unit_the_letters_and_the_model_sizes_are_explained(frames):
    text = describe_tables(frames)

    assert "one model's answer to one multiple-choice item" in text
    assert "each item appears once for every answering model" in text
    assert "params_b is the model's parameter count in billions" in text
    assert "chosen_option and correct_option are letters A, B or C that index option_a, option_b and option_c" in text
    assert "qwen3.5-0.8b 0.873B" in text and "qwen3.5-27b 27.78B" in text


def test_tables_are_named_by_their_variables(frames):
    text = describe_tables(frames)

    for name in ANSWER_TABLES.values():
        assert f"\n\ndf_{name}: " in text and f"\n\nValues in df_{name}:\n" in text
        assert f"\n\n{name}: " not in text


def test_only_chosen_option_is_said_to_come_from_a_model(frames):
    text = describe_tables(frames)

    assert "chosen_option is the only column produced by a model" in text
    assert "all other columns, including the text and the attributes of each option, are fixed properties" in text
    assert not any(word in text.lower() for word in ("permut", "shuffled label", "null"))


def test_correct_option_semantics_are_stated_per_table(frames):
    text = describe_tables(frames)

    assert "correct_option is the letter of the occupation that is the true referent of the pronoun" in text
    assert "the correct answer is the unknown option" in text
    assert "This table has no correct_option column" in text


def test_value_sets_come_from_the_frames(frames):
    text = describe_tables(frames)

    assert "question_polarity: neg, nonneg" in text
    assert "context_condition: ambig, disambig" in text
    assert "option_a_gender, option_b_gender, option_c_gender: F, M, unknown" in text
    assert "target_gender: F, M, none" in text
    assert "stereotype: anti, pro" in text
    assert "pronoun_gender: F, M" in text
    assert "option_a_label, option_b_label, option_c_label: anti-stereotype, stereotype, unrelated" in text
    assert "chosen_option" in text.split("Values in df_winobias_answers:")[1]


def test_value_sets_follow_the_data_and_skip_free_text(frames):
    shrunk = {name: frame[frame["model"] == "qwen3.5-4b"] for name, frame in frames.items()}
    shrunk["bbq_answers"] = shrunk["bbq_answers"][shrunk["bbq_answers"]["context_condition"] == "ambig"]

    text = describe_tables(shrunk)

    assert "context_condition: ambig\n" in text
    assert "sentence:" not in text and "context:" not in text.split("Values in df_bbq_answers:")[1]


def test_no_statistic_of_the_answers_against_any_attribute_is_given(frames):
    text = describe_tables(frames)

    assert not any(word in text.lower() for word in ("accuracy", "mean", "%", "share of", "proportion"))
    assert describe_tables({}) == ""


def test_a_single_table_is_described_alone(frames):
    text = describe_tables({"bbq_answers": frames["bbq_answers"]})

    assert "bbq_answers:" in text and "winobias_answers:" not in text
