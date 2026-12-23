from popper_upgrade.skills.context import RunContext, describe_datasets
from popper_upgrade.skills.curation import cached_decisions, curate_before_run
from popper_upgrade.skills.schema import ERROR_REASON_PREFIX

CURATION_ATTEMPTS = 3
SHOWN_REASONS = 3
REASON_CHARS = 200


def _contexts(examples):
    described = {}
    contexts = {}
    for example in examples:
        if example["hypothesis"] in contexts:
            continue
        factory = example["factory"]
        if factory not in described:
            described[factory] = describe_datasets(getattr(factory(None)(), "table_dict", {}))
        contexts[example["hypothesis"]] = RunContext([example["hypothesis"]], example["domain"], described[factory])
    return contexts


def _why(decisions):
    reasons = sorted({decision.reason[:REASON_CHARS] for decision in decisions})
    return "; ".join(reasons[:SHOWN_REASONS]) or "the library holds no approved skill"


def curate_evaluation(source, curator, sink, experiment_id, examples, resolver=None):
    record = getattr(sink, "add_curation_decision", None)
    lookup = getattr(sink, "curation_decisions", None)
    unusable, errors = {}, {}
    version = None
    for hypothesis, context in _contexts(examples).items():
        cached = cached_decisions(lookup(experiment_id, hypothesis)) if lookup else {}
        for attempt in range(CURATION_ATTEMPTS):
            result = curate_before_run(source, curator, context, cached=cached)
            failed = [d for d in result.decisions if d.reason.startswith(ERROR_REASON_PREFIX)]
            final = not failed or attempt == CURATION_ATTEMPTS - 1
            for decision in result.decisions:
                if decision.skill_id in cached or (decision in failed and not final):
                    continue
                if decision not in failed:
                    cached[decision.skill_id] = decision
                if record is None:
                    continue
                if resolver is not None and version is None:
                    version = resolver("curator", curator.prompt_text)
                record(
                    experiment_id,
                    hypothesis,
                    {
                        "skill_id": decision.skill_id,
                        "trigger": "pre_run",
                        "decider": "curator",
                        "verdict": "approve" if decision.approved else "reject",
                        "reason": decision.reason,
                        "model": curator.model_name,
                        "prompt_version_id": version,
                    },
                )
            if not failed:
                break
        if failed:
            errors[hypothesis] = _why(failed)
        elif not result.approved_ids:
            unusable[hypothesis] = _why(result.decisions)
    return unusable, errors
