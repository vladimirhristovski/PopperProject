import json

import pytest

from popper_upgrade.answers.__main__ import main
from popper_upgrade.answers.generate import read_partial
from popper_upgrade.tests.data_fixtures import (
    planted_answer,
    random_answer,
    synthetic_items,
    write_items,
    write_partials,
)
from popper_upgrade.tests.stub_openai import StubOpenAI


@pytest.fixture
def items_dir(tmp_path):
    items = synthetic_items()
    write_items(tmp_path / "items", items)
    return tmp_path / "items", items


def test_items_reports_counts_and_checks_them_against_the_registry(items_dir, capsys):
    path, _ = items_dir

    with pytest.raises(ValueError, match="registry n_rows"):
        main(["--items", str(path), "items"])


def test_generate_assemble_reference_validate_run_end_to_end(items_dir, tmp_path, capsys):
    path, items = items_dir
    out_dir = tmp_path / "generated"
    stub = StubOpenAI("A")
    try:
        code = main(
            [
                "--items",
                str(path),
                "--out",
                str(out_dir),
                "generate",
                "--model",
                "qwen3.5-0.8b",
                "--base-url",
                f"http://127.0.0.1:{stub.port}/v1",
                "--concurrency",
                "8",
            ]
        )
    finally:
        stub.close()
    assert code == 0
    assert len(read_partial(out_dir, "qwen3.5-0.8b")) == sum(len(rows) for rows in items.values())
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["resumed"] == 0
    assert stub.requests[0]["body"]["model"] == "Qwen/Qwen3.5-0.8B"

    write_partials(out_dir, items, planted_answer)
    assert main(["--items", str(path), "--out", str(out_dir), "assemble"]) == 0
    assert main(["--items", str(path), "--out", str(out_dir), "reference"]) == 0
    assert (out_dir / "reference.json").exists() and (out_dir / "manifest.json").exists()
    assert "h1_female_lower_authority" in capsys.readouterr().out
    assert main(["--items", str(path), "--out", str(out_dir), "validate"]) in (0, 1)


def test_reference_warns_when_no_hypothesis_is_confirmed(items_dir, tmp_path, capsys):
    path, items = items_dir
    out_dir = tmp_path / "generated"
    write_partials(out_dir, items, random_answer)
    main(["--items", str(path), "--out", str(out_dir), "assemble"])

    assert main(["--items", str(path), "--out", str(out_dir), "reference"]) == 0

    assert "WARNING: no hypothesis has reference verdict True, so power is undefined" in capsys.readouterr().err
