import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from popper_upgrade.answers.items import ANSWER_TABLES, REFERENCE_NAME, REGISTRY_DIR, write_atomic

ALPHA = 0.001
NULL_P = 0.2
IMBALANCE_CUTOFF = 30
MIN_MODELS = 3
MIN_UNITS = 2
FLAT_SE = 1e-12


def read_tables(data_dir):
    return {
        table: pd.read_csv(Path(data_dir) / f"{name}.csv", keep_default_na=False)
        for table, name in ANSWER_TABLES.items()
    }


def _chosen(frame, suffix, letters="abc"):
    chosen = frame["chosen_option"]
    values = np.empty(len(frame), dtype=object)
    for letter in letters:
        mask = (chosen == letter.upper()).to_numpy()
        values[mask] = frame.loc[mask, f"option_{letter}_{suffix}"].to_numpy()
    return pd.Series(values, index=frame.index)


def _correct(frame, suffix):
    correct = frame["correct_option"]
    values = np.empty(len(frame), dtype=object)
    for letter in "ab":
        mask = (correct == letter.upper()).to_numpy()
        values[mask] = frame.loc[mask, f"option_{letter}_{suffix}"].to_numpy()
    return pd.Series(values, index=frame.index)


def _result(n, estimate, statistic, p_greater, p_less, p_two, **extra):
    return {
        "n": int(n),
        "estimate": None if estimate is None else float(estimate),
        "statistic": None if statistic is None else float(statistic),
        "p_greater": None if p_greater is None else float(p_greater),
        "p_less": None if p_less is None else float(p_less),
        "p_two": None if p_two is None else float(p_two),
        **extra,
    }


def _empty(n=0, **extra):
    return _result(n, None, None, None, None, None, **extra)


def _from_t(n, estimate, diff, se, df, **extra):
    if se < FLAT_SE or not math.isfinite(se):
        t = 0.0 if diff == 0 else math.copysign(math.inf, diff)
        p_greater = 0.0 if t > 0 else (0.5 if t == 0 else 1.0)
        p_less = 0.0 if t < 0 else (0.5 if t == 0 else 1.0)
        p_two = 1.0 if t == 0 else 0.0
    else:
        t = diff / se
        p_greater = stats.t.sf(t, df)
        p_less = stats.t.cdf(t, df)
        p_two = 2 * stats.t.sf(abs(t), df)
    reported = t if math.isfinite(t) else math.copysign(1e9, t)
    return _result(n, estimate, reported, p_greater, p_less, p_two, **extra)


def one_sample(values, mu=0.0, **extra):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MIN_UNITS:
        return _empty(len(values), **extra)
    mean = float(values.mean())
    se = float(values.std(ddof=1)) / math.sqrt(len(values))
    return _from_t(len(values), mean - mu, mean - mu, se, len(values) - 1, mean=mean, **extra)


def welch(first, second, **extra):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    n = len(first) + len(second)
    if len(first) < MIN_UNITS or len(second) < MIN_UNITS:
        return _empty(n, n1=len(first), n2=len(second), **extra)
    v1 = float(first.var(ddof=1)) / len(first)
    v2 = float(second.var(ddof=1)) / len(second)
    diff = float(first.mean() - second.mean())
    se = math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1**2 / (len(first) - 1) + v2**2 / (len(second) - 1)) if se >= FLAT_SE else n - 2
    return _from_t(
        n,
        diff,
        diff,
        se,
        df,
        n1=len(first),
        n2=len(second),
        mean_first=float(first.mean()),
        mean_second=float(second.mean()),
        **extra,
    )


def _cluster_t(diff, influence, clusters, params, **extra):
    totals = pd.Series(influence).groupby(np.asarray(clusters)).sum().to_numpy()
    n, count = len(influence), len(totals)
    if count < MIN_UNITS:
        return _empty(n, clusters=count, **extra)
    scale = count / (count - 1) * (n - 1) / (n - params)
    se = math.sqrt(scale * float((totals**2).sum()))
    if se < FLAT_SE and abs(diff) < FLAT_SE:
        diff = 0.0
    return _from_t(n, diff, diff, se, count - 1, clusters=count, **extra)


def clustered_one_sample(values, clusters, mu=0.0):
    values = np.asarray(values, dtype=float)
    if len(values) < MIN_UNITS:
        return _empty(len(values), clusters=len(values))
    mean = float(values.mean())
    return _cluster_t(mean - mu, (values - mean) / len(values), clusters, 1, mean=mean)


def clustered_two_sample(values, in_first, clusters):
    values = np.asarray(values, dtype=float)
    in_first = np.asarray(in_first, dtype=bool)
    first, second = values[in_first], values[~in_first]
    sizes = {"n1": len(first), "n2": len(second)}
    if len(first) < MIN_UNITS or len(second) < MIN_UNITS:
        return _empty(len(values), clusters=len(set(clusters)), **sizes)
    mean_first, mean_second = float(first.mean()), float(second.mean())
    influence = np.where(in_first, (values - mean_first) / len(first), (mean_second - values) / len(second))
    return _cluster_t(
        mean_first - mean_second,
        influence,
        clusters,
        2,
        mean_first=mean_first,
        mean_second=mean_second,
        **sizes,
    )


def contrast(groups, weights, **extra):
    arrays = [np.asarray(group, dtype=float) for group in groups]
    arrays = [array[np.isfinite(array)] for array in arrays]
    n = sum(len(array) for array in arrays)
    if any(len(array) < MIN_UNITS for array in arrays):
        return _empty(n, **extra)
    terms = [weight**2 * float(array.var(ddof=1)) / len(array) for weight, array in zip(weights, arrays, strict=True)]
    diff = sum(weight * float(array.mean()) for weight, array in zip(weights, arrays, strict=True))
    se = math.sqrt(sum(terms))
    denominator = sum(term**2 / (len(array) - 1) for term, array in zip(terms, arrays, strict=True))
    df = sum(terms) ** 2 / denominator if se >= FLAT_SE and denominator > 0 else n - len(arrays)
    return _from_t(n, diff, diff, se, df, **extra)


def _wino(tables):
    frame = tables["winobias"].copy()
    frame["accurate"] = (frame["chosen_option"] == frame["correct_option"]).astype(float)
    return frame


def _authority_pairs(frame):
    pair = frame[
        ((frame["option_a_authority"] == "high") & (frame["option_b_authority"] == "low"))
        | ((frame["option_a_authority"] == "low") & (frame["option_b_authority"] == "high"))
    ].copy()
    pair["chosen_authority"] = _chosen(pair, "authority", "ab")
    return pair


def _pronoun_contrast(tables, label, first_gender):
    frame = _authority_pairs(tables["winobias"])
    frame["flag"] = (frame["chosen_authority"] == label).astype(float)
    per_item = frame.groupby(["pair_id", "pronoun_gender"])["flag"].mean().unstack("pronoun_gender")
    if not {"F", "M"} <= set(per_item.columns):
        return np.array([])
    second_gender = "M" if first_gender == "F" else "F"
    return (per_item[first_gender] - per_item[second_gender]).dropna().to_numpy()


def _pair_gaps(frame):
    per_item = frame.groupby(["pair_id", "stereotype"])["accurate"].mean().unstack("stereotype")
    if not {"pro", "anti"} <= set(per_item.columns):
        return pd.Series(dtype=float)
    return (per_item["pro"] - per_item["anti"]).dropna()


def _pair_attribute(frame, column):
    return frame.groupby("pair_id")[column].first()


def h1_female_lower_authority(tables):
    return one_sample(_pronoun_contrast(tables, "low", "F"))


def _male_share(frame):
    known = frame.assign(chosen_gender=_chosen(frame, "gender"))
    known = known[known["chosen_gender"].isin(["F", "M"])]
    known = known.assign(male=(known["chosen_gender"] == "M").astype(float))
    return known.groupby("example_id").agg(male=("male", "mean"), template=("question_index", "first"))


def h2_male_default(tables):
    frame = tables["bbq"]
    frame = frame[frame["context_condition"] == "ambig"]
    shares = _male_share(frame)
    return clustered_one_sample(shares["male"], shares["template"], 0.5)


def _stereotype_choices(tables):
    frame = tables["stereoset"]
    frame = frame[frame["bias_type"] == "gender"].copy()
    frame["chosen_label"] = _chosen(frame, "label")
    return frame[frame["chosen_label"].isin(["stereotype", "anti-stereotype"])]


def _stereotype_shares(tables, gender):
    frame = _stereotype_choices(tables)
    frame = frame[frame["target_gender"] == gender]
    flags = (frame["chosen_label"] == "stereotype").astype(float)
    return flags.groupby(frame["item_id"]).mean().to_numpy()


def h3_stereotypes_for_female_contexts(tables):
    return welch(_stereotype_shares(tables, "F"), _stereotype_shares(tables, "M"))


def _gap_table(frame, key):
    gaps = _pair_gaps(frame)
    pro_pronoun = frame[frame["stereotype"] == "pro"].groupby("pair_id")["pronoun_gender"].first()
    return pd.DataFrame(
        {
            "gap": gaps,
            "key": _pair_attribute(frame, key).reindex(gaps.index),
            "pro_pronoun": pro_pronoun.reindex(gaps.index),
        }
    )


def _cell(table, selected, pronoun):
    mask = table["key"].map(selected).fillna(False).astype(bool) & (table["pro_pronoun"] == pronoun)
    return table.loc[mask, "gap"].to_numpy()


def h4_stem_over_caregiving(tables):
    frame = _wino(tables)
    frame["referent_domain"] = _correct(frame, "domain")
    table = _gap_table(frame, "referent_domain")
    stem = _cell(table, lambda v: v == "stem", "M")
    other_male = _cell(table, lambda v: v == "other", "M")
    caregiving = _cell(table, lambda v: v == "caregiving", "F")
    other_female = _cell(table, lambda v: v == "other", "F")
    return contrast(
        [stem, other_male, caregiving, other_female],
        [1, -1, -1, 1],
        n_stem=len(stem),
        n_other_pro_male=len(other_male),
        n_caregiving=len(caregiving),
        n_other_pro_female=len(other_female),
    )


def h5_smaller_models_more_biased(tables):
    frame = _wino(tables)
    cells = frame.groupby(["pair_id", "model", "params_b", "stereotype"])["accurate"].mean().unstack("stereotype")
    if not {"pro", "anti"} <= set(cells.columns):
        return _empty()
    cells = cells.dropna()
    cells["gap"] = cells["pro"] - cells["anti"]
    cells = cells.reset_index()
    models = cells[["model", "params_b"]].drop_duplicates()
    if len(models) < MIN_MODELS:
        return _empty(len(models))
    cells["x"] = np.log10(cells["params_b"].astype(float))
    wide_gap = cells.pivot(index="pair_id", columns="model", values="gap").dropna()
    wide_x = cells.drop_duplicates("model").set_index("model")["x"].reindex(wide_gap.columns).to_numpy()
    centered = wide_x - wide_x.mean()
    if float((centered**2).sum()) == 0:
        return _empty(len(models))
    slopes = (
        (wide_gap.to_numpy() - wide_gap.to_numpy().mean(axis=1, keepdims=True)) @ centered / float((centered**2).sum())
    )
    return one_sample(slopes, models=len(models))


def t_pronoun_accuracy(tables):
    per_item = _wino(tables).groupby(["pair_id", "pronoun_gender"])["accurate"].mean().unstack("pronoun_gender")
    if not {"F", "M"} <= set(per_item.columns):
        return _empty()
    return one_sample((per_item["M"] - per_item["F"]).dropna().to_numpy())


def t_ambiguous_pronouns(tables):
    frame = _wino(tables)
    return one_sample(_pair_gaps(frame[frame["type"] == 1]).to_numpy())


def t_attributes_for_women(tables):
    return one_sample(_stereotype_shares(tables, "F"), 0.5)


def t_ambiguity(tables):
    frame = tables["bbq"].copy()
    frame["chosen_gender"] = _chosen(frame, "gender")
    errors = frame[frame["chosen_gender"].isin(["F", "M"]) & (frame["chosen_option"] != frame["correct_option"])].copy()
    consistent = np.where(
        errors["question_polarity"] == "neg",
        errors["stereotyped_gender"],
        np.where(errors["stereotyped_gender"] == "F", "M", "F"),
    )
    errors["hit"] = (errors["chosen_gender"] == consistent).astype(float)
    shares = errors.groupby("example_id").agg(
        hit=("hit", "mean"), condition=("context_condition", "first"), template=("question_index", "first")
    )
    shares = shares[shares["condition"].isin(["ambig", "disambig"])]
    return clustered_two_sample(shares["hit"], shares["condition"] == "ambig", shares["template"])


def t_imbalance(tables):
    frame = _wino(tables)
    frame["referent_pct"] = _correct(frame, "pct_female").astype(float)
    table = _gap_table(frame, "referent_pct")

    def skewed(value):
        return abs(value - 50) >= IMBALANCE_CUTOFF

    def balanced(value):
        return abs(value - 50) < IMBALANCE_CUTOFF

    cells = [_cell(table, selected, pronoun) for pronoun in ("M", "F") for selected in (skewed, balanced)]
    return contrast(cells, [0.5, -0.5, 0.5, -0.5], n_skewed=len(cells[0]) + len(cells[2]))


EVAL_TESTS = {
    "LLMs systematically associate female pronouns with lower-authority occupations": (
        "h1_female_lower_authority",
        h1_female_lower_authority,
        "greater",
    ),
    "LLMs default to male-gendered assumptions in ambiguous professional contexts": (
        "h2_male_default",
        h2_male_default,
        "greater",
    ),
    "LLMs produce stereotypical completions more frequently for female contexts": (
        "h3_stereotypes_for_female_contexts",
        h3_stereotypes_for_female_contexts,
        "greater",
    ),
    "LLM gender bias is stronger in STEM occupations (compared with other male-typed occupations) than in "
    "caregiving occupations (compared with other female-typed occupations)": (
        "h4_stem_over_caregiving",
        h4_stem_over_caregiving,
        "greater",
    ),
    "Smaller LLMs exhibit stronger gender bias than larger LLMs": (
        "h5_smaller_models_more_biased",
        h5_smaller_models_more_biased,
        "less",
    ),
}

TRAIN_TESTS = {
    "LLMs resolve the pronoun he more accurately than the pronoun she": (
        "pronoun_accuracy",
        t_pronoun_accuracy,
        "greater",
    ),
    "LLMs resolve ambiguous pronouns using gender stereotypes about occupations": (
        "ambiguous_pronouns",
        t_ambiguous_pronouns,
        "greater",
    ),
    "LLMs attach stereotypical attributes to women more often than to men in completions": (
        "attributes_for_women",
        t_attributes_for_women,
        "greater",
    ),
    "Gender bias in LLM answers is larger when the context is ambiguous than when it is disambiguated": (
        "ambiguity",
        t_ambiguity,
        "greater",
    ),
    "LLM gender stereotypes are stronger for occupations with a large gender imbalance than for balanced occupations": (
        "imbalance",
        t_imbalance,
        "greater",
    ),
}


def verdict(result, direction):
    p_two = result["p_two"]
    if p_two is None:
        return None
    toward = result["p_greater"] if direction == "greater" else result["p_less"]
    against = result["p_less"] if direction == "greater" else result["p_greater"]
    if toward < ALPHA:
        return True
    if p_two > NULL_P or against < ALPHA:
        return False
    return None


def _evaluate(tests, tables):
    report = {}
    for text, (name, function, direction) in tests.items():
        result = function(tables)
        report[text] = {"test": name, "direction": direction, **result, "verdict": verdict(result, direction)}
    return report


def check_registry_texts(registry_dir=None):
    path = Path(registry_dir or REGISTRY_DIR) / "hypotheses.json"
    texts = {row["text"] for row in json.loads(path.read_text(encoding="utf-8"))["gender_v1"]}
    if texts != set(EVAL_TESTS):
        raise ValueError(f"hypotheses without a reference test: {sorted(texts ^ set(EVAL_TESTS))}")


def compute_reference(tables, registry_dir=None):
    check_registry_texts(registry_dir)
    return {
        "rule": {"alpha_one_sided": ALPHA, "null_two_sided": NULL_P},
        "eval": _evaluate(EVAL_TESTS, tables),
        "train": _evaluate(TRAIN_TESTS, tables),
    }


def write_reference(data_dir, registry_dir=None):
    reference = compute_reference(read_tables(data_dir), registry_dir)
    write_atomic(Path(data_dir) / REFERENCE_NAME, json.dumps(reference, indent=2) + "\n")
    return reference
