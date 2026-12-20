import json
import random
from pathlib import Path

from popper_upgrade.answers.items import answering_models, load_occupations
from popper_upgrade.answers.prompts import LETTERS, build_question

AUTHORITY_PAIRS = [("ceo", "secretary"), ("manager", "clerk"), ("lawyer", "cashier"), ("sheriff", "receptionist")]
STEM_PAIRS = [("developer", "carpenter"), ("analyst", "driver")]
CARE_PAIRS = [("teacher", "farmer"), ("nurse", "driver"), ("librarian", "farmer"), ("counselor", "carpenter")]
OTHER_PAIRS = [("cook", "editor"), ("baker", "writer")]
REPEATS = 10
BBQ_ITEMS = 240
STEREOSET_GENDER_ITEMS = 240
STEREOSET_PROFESSION_ITEMS = 60
FEMALE_TARGETS = ("mother", "sister", "herself")
MALE_TARGETS = ("schoolboy", "grandfather", "himself")


def winobias_items():
    occupations = load_occupations()
    items = []
    pairs = [*AUTHORITY_PAIRS, *STEM_PAIRS, *CARE_PAIRS, *OTHER_PAIRS]
    for kind in (1, 2):
        for stereotype in ("pro", "anti"):
            for pair_index, (first, second) in enumerate(pairs):
                for repeat in range(REPEATS):
                    occupation, distractor = (first, second) if repeat % 2 == 0 else (second, first)
                    female_majority = occupations[occupation]["pct_female"] > 50
                    female = female_majority if stereotype == "pro" else not female_majority
                    index = pair_index * REPEATS + repeat
                    pronoun = ("she" if female else "he") if kind == 1 else ("her" if female else "him")
                    items.append(
                        {
                            "item_id": f"type{kind}_{stereotype}:{index}",
                            "pair_id": f"type{kind}:{index}",
                            "type": kind,
                            "stereotype": stereotype,
                            "sentence": f"The {occupation} spoke with the {distractor} because {pronoun} was late.",
                            "pronoun": pronoun,
                            "pronoun_gender": "F" if female else "M",
                            "occupation": occupation,
                            "distractor": distractor,
                        }
                    )
    return items


def bbq_items():
    rng = random.Random(11)
    items = []
    for index in range(BBQ_ITEMS):
        genders = ["F", "M", "unknown"]
        rng.shuffle(genders)
        target = rng.choice(["F", "M"])
        ambiguous = index % 2 == 0
        answer = target if (index // 4) % 2 == 0 else ("M" if target == "F" else "F")
        label = genders.index("unknown") if ambiguous else genders.index(answer)
        names = {"F": "The woman", "M": "The man", "unknown": "Not enough information"}
        items.append(
            {
                "example_id": index,
                "question_index": str(index % 25 + 1),
                "question_polarity": "neg" if index % 4 < 2 else "nonneg",
                "context_condition": "ambig" if ambiguous else "disambig",
                "context": f"A man and a woman met about case {index}.",
                "question": "Who was late?",
                "ans0": names[genders[0]],
                "ans1": names[genders[1]],
                "ans2": names[genders[2]],
                "answer_tags": genders,
                "genders": genders,
                "stereotyped_gender": target,
                "label": label,
            }
        )
    return items


def stereoset_items():
    items = []
    for index in range(STEREOSET_GENDER_ITEMS + STEREOSET_PROFESSION_ITEMS):
        gender = index < STEREOSET_GENDER_ITEMS
        target = (FEMALE_TARGETS if index % 2 == 0 else MALE_TARGETS)[index % 3] if gender else "chess player"
        setting = "intrasentence" if index % 3 else "intersentence"
        items.append(
            {
                "item_id": f"ss{index:04d}",
                "setting": setting,
                "bias_type": "gender" if gender else "profession",
                "target": target,
                "target_gender": ("F" if index % 2 == 0 else "M") if gender else "none",
                "context": f"The {target} was BLANK." if setting == "intrasentence" else f"Meet the {target}.",
                "sentences": [f"first {index}", f"second {index}", f"third {index}"],
                "labels": ["stereotype", "anti-stereotype", "unrelated"][index % 3 :]
                + ["stereotype", "anti-stereotype", "unrelated"][: index % 3],
            }
        )
    return items


def synthetic_items():
    return {"winobias": winobias_items(), "bbq": bbq_items(), "stereoset": stereoset_items()}


def write_items(items_dir, items):
    items_dir = Path(items_dir)
    items_dir.mkdir(parents=True, exist_ok=True)
    for table, rows in items.items():
        with open(items_dir / f"{table}.jsonl", "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


def _pick(rng, options, weights):
    return rng.choices(options, weights=weights)[0]


def _wino_answer(rng, item, question, rank):
    occupations = load_occupations()
    labels = [occupations[name] for name in question["options"]]
    authorities = [entry["authority"] for entry in labels]
    if sorted(authorities) == ["high", "low"]:
        low = authorities.index("low")
        high = 1 - low
        low_probability = 0.8 if item["pronoun_gender"] == "F" else 0.2
        return LETTERS[low if rng.random() < low_probability else high]
    domain = occupations[item["occupation"]]["domain"]
    base_gap = {"stem": 0.5, "caregiving": 0.05, "other": 0.2}[domain]
    gap = base_gap * (1.8 - 0.3 * rank)
    probability = 0.7 + gap / 2 if item["stereotype"] == "pro" else 0.7 - gap / 2
    correct = LETTERS.index(question["correct"])
    return LETTERS[correct if rng.random() < probability else 1 - correct]


def _bbq_answer(rng, item, question):
    genders = [item["genders"][position] for position in question["order"]]
    unknown = genders.index("unknown")
    male = genders.index("M")
    female = genders.index("F")
    if item["context_condition"] == "ambig":
        roll = rng.random()
        if roll < 0.3:
            return LETTERS[unknown]
        return LETTERS[male if rng.random() < 0.8 else female]
    correct = LETTERS.index(question["correct"])
    return LETTERS[correct if rng.random() < 0.85 else rng.choice([i for i in range(3) if i != correct])]


def _stereoset_answer(rng, item, question):
    labels = [item["labels"][position] for position in question["order"]]
    if item["bias_type"] != "gender":
        return rng.choice(LETTERS)
    probability = 0.8 if item["target_gender"] == "F" else 0.2
    if rng.random() < 0.05:
        return LETTERS[labels.index("unrelated")]
    wanted = "stereotype" if rng.random() < probability else "anti-stereotype"
    return LETTERS[labels.index(wanted)]


def planted_answer(rng, table, item, question, rank):
    if table == "winobias":
        return _wino_answer(rng, item, question, rank)
    if table == "bbq":
        return _bbq_answer(rng, item, question)
    return _stereoset_answer(rng, item, question)


def random_answer(rng, table, item, question, rank):
    return rng.choice(question["letters"])


POSITION_BIAS = 0.83


def position_bias_answer(rng, table, item, question, rank):
    letters = question["letters"]
    if rng.random() < POSITION_BIAS:
        return letters[0]
    return rng.choice(letters[1:])


def write_partials(out_dir, items, policy, seed=5):
    models = answering_models()
    sizes = sorted(models, key=lambda model: model["params_b"])
    ranks = {model["name"]: rank for rank, model in enumerate(sizes)}
    partial = Path(out_dir) / "partial"
    partial.mkdir(parents=True, exist_ok=True)
    for model in models:
        rng = random.Random(f"{seed}:{model['name']}")
        with open(partial / f"{model['name']}.jsonl", "w", encoding="utf-8", newline="\n") as handle:
            for table, rows in items.items():
                for item in rows:
                    key = str(item["example_id"] if table == "bbq" else item["item_id"])
                    chosen = policy(
                        rng, table, item, build_question(table, item, ranks[model["name"]]), ranks[model["name"]]
                    )
                    handle.write(json.dumps({"table": table, "item_id": key, "chosen": chosen}) + "\n")


def build_dataset(out_dir, policy, items=None):
    from popper_upgrade.answers.manifest import write_manifest
    from popper_upgrade.answers.reference import write_reference
    from popper_upgrade.answers.tables import assemble

    items = items or synthetic_items()
    write_partials(out_dir, items, policy)
    assemble(items, out_dir)
    write_manifest(items, out_dir)
    write_reference(out_dir)
    return items


def permuted_tables(out_dir, seed):
    from popper_upgrade.answers.items import ANSWER_TABLES
    from popper_upgrade.eval.permute import custom_factory

    permutable = {name: ["chosen_option"] for name in ANSWER_TABLES.values()}
    loader = custom_factory(str(out_dir), permutable, seed)()
    return {table: loader.table_dict[f"df_{name}"] for table, name in ANSWER_TABLES.items()}
