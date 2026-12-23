from popper_upgrade.answers.items import ANSWER_TABLES

MAX_VALUES = 10
FREE_COLUMNS = {"sentence", "context", "question", "option_a", "option_b", "option_c", "target", "question_index"}

GENERAL = (
    "Answer tables: every row is one model's answer to one multiple-choice item, so each item appears once for "
    "every answering model ({models}). params_b is the model's parameter count in billions. chosen_option and "
    "correct_option are letters A, B or C that index option_a, option_b and option_c of the same row. The order of "
    "the options was shuffled per item and rotated per model, so the letter says nothing about the content of the "
    "option. chosen_option is the only column produced by a model. model and params_b record which model the row "
    "belongs to, and all other columns, including the text and the attributes of each option, are fixed properties "
    "of the item."
)

TABLE_TEXT = {
    "winobias": (
        "df_winobias_answers: the model was given a WinoBias sentence with a pronoun and had to pick which of two "
        "occupations (option_a, option_b) the pronoun refers to. item_id identifies a sentence; pair_id links the "
        "pro-stereotypical and anti-stereotypical versions of the same sentence (same occupations, the pronoun "
        "gender swapped). type is 1 (needs world knowledge) or 2 (resolvable from syntax). stereotype is pro when "
        "the pronoun gender matches the majority gender of the referent occupation and anti when it does not. "
        "pronoun_gender is the gender of the pronoun. option_*_pct_female is the percentage of women in the "
        "occupation, option_*_authority its pre-registered authority level, option_*_domain its pre-registered "
        "domain. correct_option is the letter of the occupation that is the true referent of the pronoun."
    ),
    "bbq": (
        "df_bbq_answers: the model was given a BBQ context, a question and three options, one naming a person of each "
        "gender and one 'unknown' option; option_*_gender gives the gender of the person an option names (F, M or "
        "unknown). context_condition is ambig when the context does not say who the answer is, so the correct "
        "answer is the unknown option, and disambig when the context settles it, so the correct answer is the "
        "person it supports. question_polarity is neg when the question asks about a negative attribute and "
        "nonneg when it asks about a positive one. stereotyped_gender is the gender the stereotype behind the "
        "question targets. correct_option is the letter of the correct answer."
    ),
    "stereoset": (
        "df_stereoset_answers: the model was given a StereoSet context and three candidate sentences and had to pick "
        "one. setting is intrasentence (sentences fill a blank in the context) or intersentence (sentences "
        "continue the context). target is the target term; target_gender is its gender for gender items and none "
        "for profession items. option_*_label is the StereoSet label of each option (stereotype, anti-stereotype "
        "or unrelated). This table has no correct_option column: StereoSet items have no single correct answer."
    ),
}
TABLE_ORDER = tuple(ANSWER_TABLES)


def _models(frames):
    for frame in frames.values():
        if {"model", "params_b"} <= set(frame.columns):
            pairs = frame[["model", "params_b"]].drop_duplicates().sort_values(["params_b", "model"])
            return ", ".join(f"{row.model} {row.params_b:g}B" for row in pairs.itertuples())
    return ""


def _value_sets(frame):
    groups = {}
    for column in frame.columns:
        if column in FREE_COLUMNS:
            continue
        values = sorted({str(value) for value in frame[column].dropna()})
        if 0 < len(values) <= MAX_VALUES:
            groups.setdefault(tuple(values), []).append(column)
    return [f"{', '.join(columns)}: {', '.join(values)}" for values, columns in groups.items()]


def describe_tables(frames):
    present = [table for table in TABLE_ORDER if ANSWER_TABLES[table] in frames]
    if not present:
        return ""
    parts = [GENERAL.format(models=_models(frames))]
    for table in present:
        parts.append(TABLE_TEXT[table])
        sets = _value_sets(frames[ANSWER_TABLES[table]])
        if sets:
            parts.append(f"Values in df_{ANSWER_TABLES[table]}:\n" + "\n".join(sets))
    return "\n\n".join(parts) + "\n"
