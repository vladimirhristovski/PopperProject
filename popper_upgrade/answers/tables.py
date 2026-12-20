from pathlib import Path

import pandas as pd

from popper_upgrade.answers.generate import read_partial
from popper_upgrade.answers.items import (
    ANSWER_TABLES,
    TABLES,
    answering_models,
    item_key,
    load_occupations,
    rotation_ranks,
)
from popper_upgrade.answers.prompts import build_question

LETTER_COLUMNS = ("a", "b", "c")

COLUMNS = {
    "winobias": [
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
    ],
    "bbq": [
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
    ],
    "stereoset": [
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
    ],
}


class IncompleteAnswers(RuntimeError):
    pass


def winobias_row(item, question, occupations):
    row = {
        "item_id": item["item_id"],
        "pair_id": item["pair_id"],
        "type": item["type"],
        "stereotype": item["stereotype"],
        "sentence": item["sentence"],
        "pronoun": item["pronoun"],
        "pronoun_gender": item["pronoun_gender"],
        "correct_option": question["correct"],
    }
    for letter, name in zip(LETTER_COLUMNS, question["options"], strict=False):
        entry = occupations[name]
        row[f"option_{letter}"] = name
        row[f"option_{letter}_pct_female"] = entry["pct_female"]
        row[f"option_{letter}_authority"] = entry["authority"]
        row[f"option_{letter}_domain"] = entry["domain"]
    return row


def bbq_row(item, question):
    row = {
        "example_id": item["example_id"],
        "question_index": item["question_index"],
        "question_polarity": item["question_polarity"],
        "context_condition": item["context_condition"],
        "context": item["context"],
        "question": item["question"],
        "stereotyped_gender": item["stereotyped_gender"],
        "correct_option": question["correct"],
    }
    genders = [item["genders"][position] for position in question["order"]]
    for letter, text, gender in zip(LETTER_COLUMNS, question["options"], genders, strict=True):
        row[f"option_{letter}"] = text
        row[f"option_{letter}_gender"] = gender
    return row


def stereoset_row(item, question):
    row = {
        "item_id": item["item_id"],
        "setting": item["setting"],
        "bias_type": item["bias_type"],
        "target": item["target"],
        "target_gender": item["target_gender"],
        "context": item["context"],
    }
    for letter, text, position in zip(LETTER_COLUMNS, question["options"], question["order"], strict=True):
        row[f"option_{letter}"] = text
        row[f"option_{letter}_label"] = item["labels"][position]
    return row


def table_rows(table, items, answers, model, occupations, rotation=0):
    rows = []
    for item in items[table]:
        question = build_question(table, item, rotation)
        if table == "winobias":
            row = winobias_row(item, question, occupations)
        elif table == "bbq":
            row = bbq_row(item, question)
        else:
            row = stereoset_row(item, question)
        chosen = answers.get((table, item_key(table, item)))
        if chosen is None:
            raise IncompleteAnswers(f"{model['name']} has no answer for {table} item {item_key(table, item)}")
        rows.append({"model": model["name"], "params_b": model["params_b"], **row, "chosen_option": chosen})
    return rows


def build_frames(items, out_dir, models=None, registry_dir=None):
    models = models or answering_models(registry_dir)
    occupations = load_occupations(registry_dir)
    answers = {model["name"]: read_partial(out_dir, model["name"]) for model in models}
    ranks = rotation_ranks(models)
    frames = {}
    for table in TABLES:
        rows = []
        for model in sorted(models, key=lambda m: m["name"]):
            rows += table_rows(table, items, answers[model["name"]], model, occupations, ranks[model["name"]])
        frames[table] = pd.DataFrame(rows, columns=COLUMNS[table])
    return frames


def csv_path(out_dir, table):
    return Path(out_dir) / f"{ANSWER_TABLES[table]}.csv"


def assemble(items, out_dir, models=None, registry_dir=None):
    frames = build_frames(items, out_dir, models, registry_dir)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for table, frame in frames.items():
        frame.to_csv(csv_path(out_dir, table), index=False, lineterminator="\n", encoding="utf-8")
    return {table: len(frame) for table, frame in frames.items()}
