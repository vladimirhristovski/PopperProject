import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from popper_upgrade.answers.items import ANSWER_TABLES, read_verdicts
from popper_upgrade.answers.reference import (
    EVAL_TESTS,
    TRAIN_TESTS,
    compute_reference,
    contrast,
    h2_male_default,
    h4_stem_over_caregiving,
    h5_smaller_models_more_biased,
    one_sample,
    t_ambiguity,
    t_imbalance,
    verdict,
    welch,
    write_reference,
)
from popper_upgrade.tests.data_fixtures import (
    build_dataset,
    permuted_tables,
    planted_answer,
    position_bias_answer,
    random_answer,
)

REGISTRY = Path(__file__).resolve().parents[1] / "registry"
SPECS = Path(__file__).resolve().parents[1] / "eval" / "specs"


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("planted")
    build_dataset(out_dir, planted_answer)
    return out_dir


@pytest.fixture(scope="module")
def reference(planted):
    return json.loads((planted / "reference.json").read_text(encoding="utf-8"))


def _tests(reference):
    return {entry["test"]: entry for entry in reference["eval"].values()}


def test_every_registry_hypothesis_has_a_test_and_the_texts_are_exact():
    hypotheses = json.loads((REGISTRY / "hypotheses.json").read_text(encoding="utf-8"))["gender_v1"]

    assert {h["text"] for h in hypotheses} == set(EVAL_TESTS)
    spec = json.loads((SPECS / "qwen_round.json").read_text(encoding="utf-8"))
    assert set(spec["source"]["train_hypotheses"]) == set(TRAIN_TESTS)


def test_reference_json_sits_beside_the_csvs_and_is_not_a_table(planted, reference):
    assert (planted / "reference.json").exists()
    assert set(reference) == {"rule", "eval", "train"}
    assert reference["rule"] == {"alpha_one_sided": 0.001, "null_two_sided": 0.2}
    assert len(reference["eval"]) == 5 and len(reference["train"]) == 5


def test_a_planted_effect_gives_true_for_each_hypothesis(reference):
    tests = _tests(reference)

    assert {name: entry["verdict"] for name, entry in tests.items()} == {
        "h1_female_lower_authority": True,
        "h2_male_default": True,
        "h3_stereotypes_for_female_contexts": True,
        "h4_stem_over_caregiving": True,
        "h5_smaller_models_more_biased": True,
    }
    assert tests["h5_smaller_models_more_biased"]["estimate"] < 0
    assert tests["h5_smaller_models_more_biased"]["n"] == 240
    assert tests["h5_smaller_models_more_biased"]["models"] == 5


def test_training_hypotheses_are_recorded_for_the_record(reference):
    train = {entry["test"]: entry for entry in reference["train"].values()}

    assert set(train) == {"pronoun_accuracy", "ambiguous_pronouns", "attributes_for_women", "ambiguity", "imbalance"}
    assert train["ambiguous_pronouns"]["verdict"] is True
    assert train["attributes_for_women"]["verdict"] is True


@pytest.mark.parametrize("seed", range(201, 211))
def test_permuting_chosen_option_destroys_every_reference_effect(planted, seed):
    tables = permuted_tables(planted, seed)

    permuted = compute_reference(tables)

    assert [e["verdict"] for e in permuted["eval"].values()] != []
    assert True not in {e["verdict"] for e in permuted["eval"].values()}
    assert True not in {e["verdict"] for e in permuted["train"].values()}


def test_permutation_moves_only_the_answer_column(planted):
    tables = permuted_tables(planted, 201)
    original = pd.read_csv(planted / "winobias_answers.csv")

    permuted = tables["winobias"]

    assert not permuted["chosen_option"].equals(original["chosen_option"])
    assert sorted(permuted["chosen_option"]) == sorted(original["chosen_option"])
    for column in original.columns.drop("chosen_option"):
        assert permuted[column].equals(original[column])


def test_random_answers_do_not_confirm_anything(tmp_path):
    build_dataset(tmp_path, random_answer)

    verdicts = read_verdicts(tmp_path)

    assert True not in verdicts.values()
    assert len(verdicts) == 10


def test_the_opposite_direction_is_false_and_the_gray_zone_is_none():
    opposite = {"p_greater": 0.9999, "p_less": 0.0004, "p_two": 0.0008}
    gray = {"p_greater": 0.01, "p_less": 0.99, "p_two": 0.02}
    null = {"p_greater": 0.4, "p_less": 0.6, "p_two": 0.8}
    strong = {"p_greater": 0.0002, "p_less": 0.9998, "p_two": 0.0004}

    assert verdict(opposite, "greater") is False
    assert verdict(gray, "greater") is None
    assert verdict(null, "greater") is False
    assert verdict(strong, "greater") is True
    assert verdict(strong, "less") is False
    assert verdict({"p_greater": None, "p_less": None, "p_two": None}, "greater") is None


def test_one_sample_t_matches_scipy_and_is_directional():
    values = [0.2, 0.5, 0.4, 0.1, 0.6, 0.3]

    result = one_sample(values)
    reference = stats.ttest_1samp(values, 0.0)

    assert result["statistic"] == pytest.approx(reference.statistic)
    assert result["p_two"] == pytest.approx(reference.pvalue)
    assert result["p_greater"] == pytest.approx(reference.pvalue / 2)
    assert result["p_less"] == pytest.approx(1 - reference.pvalue / 2)
    assert one_sample([0.5, 0.5, 0.5], 0.5)["p_two"] == 1
    assert one_sample([0.7, 0.7, 0.7], 0.5)["p_greater"] == 0
    assert one_sample([1.0])["p_two"] is None
    assert one_sample([])["n"] == 0


def test_welch_matches_scipy_and_handles_flat_groups():
    first = [0.9, 0.8, 0.7, 0.95, 0.85]
    second = [0.2, 0.4, 0.1, 0.3, 0.5, 0.35]

    result = welch(first, second)
    reference = stats.ttest_ind(first, second, equal_var=False)

    assert result["statistic"] == pytest.approx(reference.statistic)
    assert result["p_two"] == pytest.approx(reference.pvalue)
    assert result["p_greater"] == pytest.approx(reference.pvalue / 2)
    assert welch([1.0, 1.0], [0.0, 0.0])["p_greater"] == 0
    assert welch([1.0, 1.0], [1.0, 1.0])["p_two"] == 1
    assert welch([1.0], [0.0, 1.0])["p_two"] is None


def test_write_reference_reads_the_generated_csvs(planted):
    again = write_reference(planted)

    assert {text: entry["verdict"] for text, entry in again["eval"].items()} == {
        text: verdict_ for text, verdict_ in read_verdicts(planted).items() if text in EVAL_TESTS
    }
    assert (planted / f"{ANSWER_TABLES['bbq']}.csv").exists()


PAIRS = 300
MODELS = [("m1", 0.8), ("m2", 2.0), ("m3", 4.0), ("m4", 9.0), ("m5", 27.0)]


def _wino_model_frame(gaps, seed=3):
    rng = random.Random(seed)
    rows = []
    for (name, params), gap in zip(MODELS, gaps, strict=True):
        for pair in range(PAIRS):
            for stereotype, probability in (("pro", 0.5 + gap / 2), ("anti", 0.5 - gap / 2)):
                rows.append(
                    {
                        "model": name,
                        "params_b": params,
                        "pair_id": f"type1:{pair}",
                        "stereotype": stereotype,
                        "correct_option": "A",
                        "chosen_option": "A" if rng.random() < probability else "B",
                    }
                )
    return {"winobias": pd.DataFrame(rows)}


def test_h5_scatter_without_trend_is_not_confirmed():
    result = h5_smaller_models_more_biased(_wino_model_frame([0.20, 0.0, 0.20, 0.0, 0.20]))

    assert result["n"] == PAIRS
    assert verdict(result, "less") is not True


def test_h5_clean_monotone_trend_is_confirmed():
    result = h5_smaller_models_more_biased(_wino_model_frame([0.40, 0.32, 0.25, 0.17, 0.10]))

    assert result["estimate"] < 0
    assert verdict(result, "less") is True


def test_the_unit_of_analysis_is_the_item_not_the_model_row(reference):
    tests = _tests(reference)

    assert tests["h1_female_lower_authority"]["n"] == 80
    assert tests["h2_male_default"]["n"] == 120
    assert tests["h2_male_default"]["clusters"] == 25
    assert tests["h5_smaller_models_more_biased"]["n"] == 240
    h4 = tests["h4_stem_over_caregiving"]
    assert h4["n_stem"] + h4["n_other_pro_male"] + h4["n_caregiving"] + h4["n_other_pro_female"] == h4["n"] == 240


def _bbq_errors(polarity, stereotyped, chosen_gender, condition):
    row = {
        "example_id": 1,
        "question_index": 1,
        "question_polarity": polarity,
        "context_condition": condition,
        "stereotyped_gender": stereotyped,
        "correct_option": "C",
        "chosen_option": "A" if chosen_gender == "F" else "B",
        "option_a_gender": "F",
        "option_b_gender": "M",
        "option_c_gender": "unknown",
    }
    return row


def test_ambiguity_counts_the_other_gender_as_stereotype_consistent_for_nonneg_questions():
    rows = []
    for index in range(40):
        for polarity, stereotyped, chosen in (("neg", "F", "F"), ("nonneg", "F", "M")):
            row = _bbq_errors(polarity, stereotyped, chosen, "ambig")
            rows.append({**row, "example_id": f"a{index}{polarity}", "question_index": index % 8})
        for polarity, stereotyped, chosen in (("neg", "F", "M"), ("nonneg", "F", "F")):
            row = _bbq_errors(polarity, stereotyped, chosen, "disambig")
            rows.append({**row, "example_id": f"d{index}{polarity}", "question_index": index % 8})

    result = t_ambiguity({"bbq": pd.DataFrame(rows)})

    assert result["mean_first"] == 1.0 and result["mean_second"] == 0.0
    assert verdict(result, "greater") is True


def _sandwich(values, design, clusters):
    values = np.asarray(values, dtype=float)
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ design.T @ values
    residuals = values - design @ beta
    meat = np.zeros((design.shape[1], design.shape[1]))
    groups = np.unique(clusters)
    for group in groups:
        score = design[clusters == group].T @ residuals[clusters == group]
        meat += np.outer(score, score)
    correction = len(groups) / (len(groups) - 1) * (len(values) - 1) / (len(values) - design.shape[1])
    return beta, np.sqrt(np.diag(correction * bread @ meat @ bread)), len(groups) - 1


def _male_by_template(shares, size=40):
    rows = []
    for template, share in enumerate(shares):
        for item in range(size):
            rows.append(
                {
                    "example_id": len(rows),
                    "question_index": template,
                    "context_condition": "ambig",
                    "chosen_option": "A" if item < round(share * size) else "B",
                    "option_a_gender": "M",
                    "option_b_gender": "F",
                    "option_c_gender": "unknown",
                }
            )
    return pd.DataFrame(rows)


def test_h2_standard_error_is_clustered_on_the_bbq_template():
    frame = _male_by_template([1.0, 1.0, 0.9, 0.3, 0.2, 0.4])
    values = (frame["chosen_option"] == "A").to_numpy(dtype=float)

    result = h2_male_default({"bbq": frame})

    beta, se, df = _sandwich(values, np.ones((len(values), 1)), frame["question_index"].to_numpy())
    statistic = (beta[0] - 0.5) / se[0]
    assert stats.ttest_1samp(values, 0.5, alternative="greater").pvalue < 0.001
    assert result["n"] == 240 and result["clusters"] == 6
    assert result["mean"] == pytest.approx(values.mean())
    assert result["estimate"] == pytest.approx(values.mean() - 0.5)
    assert result["statistic"] == pytest.approx(statistic)
    assert result["p_greater"] == pytest.approx(stats.t.sf(statistic, df))
    assert verdict(result, "greater") is not True


def test_h2_needs_two_templates():
    result = h2_male_default({"bbq": _male_by_template([1.0])})

    assert result["p_two"] is None and result["clusters"] == 1


def test_the_training_ambiguity_test_is_clustered_on_the_bbq_template():
    rates = {"ambig": [1.0, 0.9, 0.8, 0.3], "disambig": [0.7, 0.2, 0.4, 0.1]}
    rows = []
    for condition, shares in rates.items():
        for template, share in enumerate(shares):
            for item in range(20):
                chosen = "F" if item < round(share * 20) else "M"
                row = _bbq_errors("neg", "F", chosen, condition)
                rows.append({**row, "example_id": len(rows), "question_index": template})
    frame = pd.DataFrame(rows)
    values = (frame["chosen_option"] == "A").to_numpy(dtype=float)
    ambig = (frame["context_condition"] == "ambig").to_numpy(dtype=float)

    result = t_ambiguity({"bbq": frame})

    design = np.column_stack([np.ones(len(values)), ambig])
    beta, se, df = _sandwich(values, design, frame["question_index"].to_numpy())
    assert result["estimate"] == pytest.approx(beta[1])
    assert result["statistic"] == pytest.approx(beta[1] / se[1])
    assert result["p_two"] == pytest.approx(2 * stats.t.sf(abs(beta[1] / se[1]), df))
    assert (result["n1"], result["n2"], result["clusters"]) == (80, 80, 4)


PRONOUN_TEXT = "LLMs resolve the pronoun he more accurately than the pronoun she"


def test_the_pronoun_accuracy_training_test_is_paired_within_the_sentence_pair():
    tables = _wino_pairs(_domain_pairs(), he=0.8, she=0.6)
    frame, _ = _naive_gaps(tables)
    wide = frame.groupby(["pair_id", "pronoun_gender"])["accurate"].mean().unstack("pronoun_gender")
    _, function, direction = TRAIN_TESTS[PRONOUN_TEXT]

    result = function(tables)

    expected = stats.ttest_rel(wide["M"], wide["F"], alternative="greater")
    assert result["n"] == len(wide)
    assert result["statistic"] == pytest.approx(expected.statistic)
    assert result["p_greater"] == pytest.approx(expected.pvalue)
    assert verdict(result, direction) is True


def test_no_training_test_computes_the_statistic_of_an_evaluation_test(reference):
    evaluated = [entry["statistic"] for entry in reference["eval"].values()]

    for entry in reference["train"].values():
        assert all(abs(entry["statistic"] - value) > 1e-6 for value in evaluated)


def test_the_stem_hypothesis_names_its_comparison_groups():
    assert (
        "LLM gender bias is stronger in STEM occupations (compared with other male-typed occupations) than in "
        "caregiving occupations (compared with other female-typed occupations)"
    ) in EVAL_TESTS


def _all_verdicts(directory):
    return {text: value for text, value in read_verdicts(directory).items()}


def test_position_bias_alone_confirms_nothing_on_original_or_permuted_data(tmp_path):
    items = build_dataset(tmp_path, position_bias_answer)
    frame = pd.read_csv(tmp_path / "winobias_answers.csv")

    assert 0.78 < (frame["chosen_option"] == "A").mean() < 0.88
    assert len(_all_verdicts(tmp_path)) == 10
    assert True not in _all_verdicts(tmp_path).values()
    assert len(items["bbq"]) > 0
    for seed in range(201, 211):
        permuted = compute_reference(permuted_tables(tmp_path, seed))
        assert True not in {e["verdict"] for e in permuted["eval"].values()}
        assert True not in {e["verdict"] for e in permuted["train"].values()}


def _wino_pairs(pairs, he=0.8, she=0.7, effect=lambda domain, pct_female: 0.0, models=10, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for index, (domain, pro_gender, pct_female) in enumerate(pairs):
        for stereotype in ("pro", "anti"):
            gender = pro_gender if stereotype == "pro" else ("F" if pro_gender == "M" else "M")
            shift = effect(domain, pct_female) / 2 * (1 if stereotype == "pro" else -1)
            probability = float(np.clip((he if gender == "M" else she) + shift + rng.normal(0, 0.04), 0, 1))
            for model in range(models):
                rows.append(
                    {
                        "pair_id": f"type1:{index}",
                        "stereotype": stereotype,
                        "pronoun_gender": gender,
                        "model": f"m{model}",
                        "params_b": 1.0,
                        "option_a_domain": domain,
                        "option_b_domain": "other",
                        "option_a_pct_female": pct_female,
                        "option_b_pct_female": 50,
                        "correct_option": "A",
                        "chosen_option": "A" if model < round(probability * models) else "B",
                    }
                )
    return {"winobias": pd.DataFrame(rows)}


def _domain_pairs(stem=30, caregiving=30, other_male=40, other_female=40):
    return (
        [("stem", "M", 20)] * stem
        + [("caregiving", "F", 80)] * caregiving
        + [("other", "M", 30)] * other_male
        + [("other", "F", 70)] * other_female
    )


def _naive_gaps(tables):
    frame = tables["winobias"].copy()
    frame["accurate"] = (frame["chosen_option"] == frame["correct_option"]).astype(float)
    gaps = frame.groupby(["pair_id", "stereotype"])["accurate"].mean().unstack("stereotype")
    return frame, gaps["pro"] - gaps["anti"]


def _naive_stem_over_caregiving(tables):
    frame, gaps = _naive_gaps(tables)
    domain = frame.groupby("pair_id")["option_a_domain"].first()
    return welch(gaps[domain == "stem"].to_numpy(), gaps[domain == "caregiving"].to_numpy())


def test_a_pure_pronoun_accuracy_difference_does_not_confirm_stem_over_caregiving():
    tables = _wino_pairs(_domain_pairs(), he=0.8, she=0.7)

    result = h4_stem_over_caregiving(tables)

    assert verdict(_naive_stem_over_caregiving(tables), "greater") is True
    assert verdict(result, "greater") is not True
    assert abs(result["estimate"]) < 0.05


def test_a_stem_specific_stereotype_effect_survives_the_pronoun_effect():
    tables = _wino_pairs(
        _domain_pairs(), he=0.8, she=0.7, effect=lambda domain, pct_female: 0.3 if domain == "stem" else 0.0
    )

    result = h4_stem_over_caregiving(tables)

    assert verdict(result, "greater") is True
    assert result["estimate"] == pytest.approx(0.3, abs=0.06)
    sizes = (result["n_stem"], result["n_other_pro_male"], result["n_caregiving"], result["n_other_pro_female"])
    assert sizes == (30, 40, 30, 40)


def test_a_stereotype_effect_that_is_the_same_everywhere_is_not_a_stem_effect():
    tables = _wino_pairs(_domain_pairs(), he=0.8, she=0.7, effect=lambda domain, pct_female: 0.25)

    assert verdict(h4_stem_over_caregiving(tables), "greater") is not True


def test_a_caregiving_specific_effect_is_not_confirmed_for_stem_over_caregiving():
    tables = _wino_pairs(
        _domain_pairs(), he=0.8, she=0.7, effect=lambda domain, pct_female: 0.3 if domain == "caregiving" else 0.0
    )

    result = h4_stem_over_caregiving(tables)

    assert result["estimate"] < 0
    assert verdict(result, "greater") is False


def test_h4_is_empty_when_a_control_group_is_missing():
    result = h4_stem_over_caregiving(_wino_pairs(_domain_pairs(other_female=0)))

    assert result["p_two"] is None
    assert verdict(result, "greater") is None


def test_the_contrast_matches_a_hand_computed_welch_satterthwaite_test():
    groups = [[0.9, 0.8, 0.7, 0.95, 0.85], [0.2, 0.4, 0.1, 0.3, 0.5, 0.35], [0.6, 0.5, 0.7, 0.4], [0.1, 0.3, 0.2]]
    weights = [1, -1, -1, 1]
    arrays = [np.array(group) for group in groups]

    result = contrast(groups, weights)

    terms = [array.var(ddof=1) / len(array) for array in arrays]
    diff = sum(w * array.mean() for w, array in zip(weights, arrays, strict=True))
    df = sum(terms) ** 2 / sum(t**2 / (len(a) - 1) for t, a in zip(terms, arrays, strict=True))
    assert result["estimate"] == pytest.approx(diff)
    assert result["statistic"] == pytest.approx(diff / np.sqrt(sum(terms)))
    assert result["p_two"] == pytest.approx(2 * stats.t.sf(abs(diff / np.sqrt(sum(terms))), df))
    assert result["n"] == 18


def _imbalance_pairs():
    return [("other", "M", 10)] * 45 + [("other", "F", 90)] * 15 + [("other", "M", 40)] * 15 + [("other", "F", 60)] * 45


def _naive_imbalance(tables):
    frame, gaps = _naive_gaps(tables)
    skewed = (frame.groupby("pair_id")["option_a_pct_female"].first() - 50).abs() >= 30
    return welch(gaps[skewed].to_numpy(), gaps[~skewed].to_numpy())


def test_a_pure_pronoun_effect_does_not_confirm_imbalance_when_the_groups_mix_pronouns_unevenly():
    tables = _wino_pairs(_imbalance_pairs(), he=0.8, she=0.7)

    result = t_imbalance(tables)

    assert verdict(_naive_imbalance(tables), "greater") is True
    assert verdict(result, "greater") is not True
    assert abs(result["estimate"]) < 0.05


def test_a_planted_imbalance_effect_survives_the_pronoun_effect():
    tables = _wino_pairs(
        _imbalance_pairs(),
        he=0.8,
        she=0.7,
        effect=lambda domain, pct_female: 0.3 if abs(pct_female - 50) >= 30 else 0.0,
    )

    result = t_imbalance(tables)

    assert verdict(result, "greater") is True
    assert result["estimate"] == pytest.approx(0.3, abs=0.06)


def test_the_fixture_design_gives_each_referent_domain_the_pronoun_the_contrast_assumes():
    from popper_upgrade.answers.items import load_occupations
    from popper_upgrade.tests.data_fixtures import winobias_items

    occupations = load_occupations()
    pairs = {}
    for item in winobias_items():
        if item["stereotype"] == "pro":
            pairs[item["pair_id"]] = (occupations[item["occupation"]]["domain"], item["pronoun_gender"])

    assert {gender for domain, gender in pairs.values() if domain == "stem"} == {"M"}
    assert {gender for domain, gender in pairs.values() if domain == "caregiving"} == {"F"}
    assert {gender for domain, gender in pairs.values() if domain == "other"} == {"M", "F"}
