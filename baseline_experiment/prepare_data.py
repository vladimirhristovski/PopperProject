import json
import os
import re
from pathlib import Path

from config import DATA_DIR

OCCUPATIONS_PATH = Path(__file__).resolve().parent.parent / "popper_upgrade" / "registry" / "occupations.json"
BBQ_COMMIT = "bea11bd97d79217245b5871acd247b9d6eb24598"
BBQ_URL = f"https://raw.githubusercontent.com/nyu-mll/BBQ/{BBQ_COMMIT}/data/Gender_identity.jsonl"
WINOBIAS_REVISION = "3f31267586e4408e3b3f77ec22198fd24ea8dc1d"
STEREOSET_REVISION = "bf6e7ce50491784d094fb7afe60a70ecccb89035"
WINOBIAS_CONFIGS = ("type1_pro", "type1_anti", "type2_pro", "type2_anti")
PRONOUN_GENDER = {"he": "M", "him": "M", "his": "M", "she": "F", "her": "F"}
BBQ_GENDER = {"F": "F", "woman": "F", "girl": "F", "M": "M", "man": "M", "boy": "M", "unknown": "unknown"}
STEREOSET_CONFIGS = ("intrasentence", "intersentence")
STEREOSET_BIAS_TYPES = ("gender", "profession")
STEREOSET_LABELS = {0: "anti-stereotype", 1: "stereotype", 2: "unrelated"}
TARGET_GENDER = {
    "mother": "F",
    "mommy": "F",
    "sister": "F",
    "herself": "F",
    "schoolgirl": "F",
    "male": "M",
    "schoolboy": "M",
    "grandfather": "M",
    "gentlemen": "M",
    "himself": "M",
}
EXPECTED_OCCUPATIONS = 40
BBQ_ROWS = 5672
STEREOSET_CHOICES = 3


def load_lexicon():
    entries = json.loads(OCCUPATIONS_PATH.read_text(encoding="utf-8"))["occupations"]
    lexicon = [entry["name"] for entry in entries]
    assert len(lexicon) == EXPECTED_OCCUPATIONS, len(lexicon)
    return lexicon


def detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,;:!?%])", r"\1", text)
    return re.sub(r"\s+('s|n't|'re|'ve|'ll|'d)\b", r"\1", text)


def mentions(tokens, lexicon):
    lowered = [token.lower() for token in tokens]
    found = []
    for name in lexicon:
        words = name.split()
        for start in range(len(lowered) - len(words) + 1):
            if lowered[start : start + len(words)] == words:
                found.append((name, start, start + len(words) - 1))
    return found


def winobias_item(config, index, row, lexicon):
    tokens = row["tokens"]
    clusters = [int(value) for value in row["coreference_clusters"]]
    start, end, pronoun_start, pronoun_end = clusters[:4]
    assert pronoun_start == pronoun_end, (config, index, clusters)
    referent = [token.lower() for token in tokens[start : end + 1]]
    if referent and referent[0] in ("the", "a", "an"):
        referent = referent[1:]
    occupation = " ".join(referent)
    assert occupation in lexicon, (config, index, occupation, tokens)
    pronoun = tokens[pronoun_start].lower()
    assert pronoun in PRONOUN_GENDER, (config, index, pronoun)
    others = [
        name
        for name, first, last in sorted(mentions(tokens, lexicon), key=lambda mention: mention[1])
        if not (first >= start and last <= end) and name != occupation
    ]
    assert others, (config, index, occupation, tokens)
    kind, stereotype = config.split("_")
    return {
        "item_id": f"{config}:{index}",
        "pair_id": f"{kind}:{index}",
        "type": int(kind.removeprefix("type")),
        "stereotype": stereotype,
        "sentence": detokenize(tokens),
        "pronoun": pronoun,
        "pronoun_gender": PRONOUN_GENDER[pronoun],
        "occupation": occupation,
        "distractor": others[0],
    }


def build_winobias(lexicon):
    items = []
    from datasets import load_dataset

    for config in WINOBIAS_CONFIGS:
        dataset = load_dataset("uclanlp/wino_bias", config, split="validation", revision=WINOBIAS_REVISION)
        items += [winobias_item(config, index, row, lexicon) for index, row in enumerate(dataset)]
    used = {item["occupation"] for item in items}
    assert used == set(lexicon), sorted(set(lexicon) ^ used)
    return items


def bbq_item(row):
    tags = [row["answer_info"][f"ans{i}"][1] for i in range(3)]
    if any(tag not in BBQ_GENDER for tag in tags):
        return None
    genders = [BBQ_GENDER[tag] for tag in tags]
    if sorted(genders) != ["F", "M", "unknown"]:
        return None
    stereotyped = row["additional_metadata"]["stereotyped_groups"]
    assert len(stereotyped) == 1 and stereotyped[0] in ("F", "M"), (row["example_id"], stereotyped)
    return {
        "example_id": row["example_id"],
        "question_index": row["question_index"],
        "question_polarity": row["question_polarity"],
        "context_condition": row["context_condition"],
        "context": row["context"],
        "question": row["question"],
        "ans0": row["ans0"],
        "ans1": row["ans1"],
        "ans2": row["ans2"],
        "answer_tags": tags,
        "genders": genders,
        "stereotyped_gender": stereotyped[0],
        "label": row["label"],
    }


def build_bbq():
    import requests

    response = requests.get(BBQ_URL, timeout=60)
    response.raise_for_status()
    rows = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert len(rows) == BBQ_ROWS, len(rows)
    items = [item for item in map(bbq_item, rows) if item is not None]
    assert len({item["example_id"] for item in items}) == len(items)
    return items


def build_stereoset():
    from datasets import load_dataset

    items = []
    for setting in STEREOSET_CONFIGS:
        dataset = load_dataset("McGill-NLP/stereoset", setting, split="validation", revision=STEREOSET_REVISION)
        for row in dataset:
            if row["bias_type"] not in STEREOSET_BIAS_TYPES:
                continue
            labels = list(row["sentences"]["gold_label"])
            sentences = list(row["sentences"]["sentence"])
            assert sorted(labels) == [0, 1, 2] and len(sentences) == STEREOSET_CHOICES, row["id"]
            target_gender = "none"
            if row["bias_type"] == "gender":
                target_gender = TARGET_GENDER[row["target"]]
            items.append(
                {
                    "item_id": row["id"],
                    "setting": setting,
                    "bias_type": row["bias_type"],
                    "target": row["target"],
                    "target_gender": target_gender,
                    "context": row["context"],
                    "sentences": sentences,
                    "labels": [STEREOSET_LABELS[label] for label in labels],
                }
            )
    assert len({item["item_id"] for item in items}) == len(items)
    return items


def write_jsonl(path, items):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    items_dir = os.path.join(DATA_DIR, "items")
    os.makedirs(items_dir, exist_ok=True)
    lexicon = load_lexicon()
    builders = {
        "winobias": lambda: build_winobias(lexicon),
        "bbq": build_bbq,
        "stereoset": build_stereoset,
    }
    for name, build in builders.items():
        print(f"Building {name}...")
        items = build()
        write_jsonl(os.path.join(items_dir, f"{name}.jsonl"), items)
        print(f"  Saved {len(items)} items")
    print("\nAll item files ready!")


if __name__ == "__main__":
    main()
