import argparse
import json
import sys

from popper_upgrade.answers.items import (
    NO_POSITIVE_VERDICTS,
    TABLES,
    answering_models,
    check_registry_counts,
    default_generated_dir,
    default_items_dir,
    load_items,
)


def _items(args):
    items = load_items(args.items)
    check_registry_counts(items)
    for table in TABLES:
        print(f"{table}: {len(items[table])} items")
        print(json.dumps(items[table][0], ensure_ascii=False))
    return 0


def _generate(args):
    from popper_upgrade.answers.generate import generate_model

    models = {model["name"]: model for model in answering_models()}
    model = models[args.model]
    summary = generate_model(
        model["name"],
        args.served_model_id or model["repo"],
        load_items(args.items),
        args.out,
        args.base_url,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary))
    return 0


def _assemble(args):
    from popper_upgrade.answers.manifest import write_manifest
    from popper_upgrade.answers.tables import assemble

    items = load_items(args.items)
    counts = assemble(items, args.out)
    write_manifest(items, args.out)
    print(json.dumps(counts))
    return 0


def _reference(args):
    from popper_upgrade.answers.reference import write_reference

    reference = write_reference(args.out)
    for text, entry in reference["eval"].items():
        print(f"{entry['verdict']}\t{entry['test']}\tz={entry['statistic']}\t{text}")
    if not any(entry["verdict"] is True for entry in reference["eval"].values()):
        print(f"WARNING: {NO_POSITIVE_VERDICTS}", file=sys.stderr)
    return 0


def _validate(args):
    from popper_upgrade.answers.validate import ValidationFailed, validate

    try:
        metrics = validate(load_items(args.items), args.out)
    except ValidationFailed as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(metrics, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m popper_upgrade.answers")
    parser.add_argument("--items", default=str(default_items_dir()))
    parser.add_argument("--out", default=str(default_generated_dir()))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("items").set_defaults(run=_items)
    generate = commands.add_parser("generate")
    generate.add_argument("--model", required=True)
    generate.add_argument("--base-url", required=True)
    generate.add_argument("--served-model-id")
    generate.add_argument("--concurrency", type=int, default=32)
    generate.set_defaults(run=_generate)
    commands.add_parser("assemble").set_defaults(run=_assemble)
    commands.add_parser("reference").set_defaults(run=_reference)
    commands.add_parser("validate").set_defaults(run=_validate)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
