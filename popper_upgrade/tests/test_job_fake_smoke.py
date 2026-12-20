import json

import pytest

from cluster import common, phase0, store
from cluster import job as job_module
from popper_upgrade.skills.embedding import Embedder
from popper_upgrade.tests.data_fixtures import synthetic_items, write_items


@pytest.fixture
def real_embedder():
    try:
        Embedder()
    except Exception as e:
        pytest.skip(f"the sentence embedder is not available: {e}")


def test_fake_smoke_covers_phase_zero_the_judge_canary_learn_and_evaluate(real_embedder, tmp_path, monkeypatch, capsys):
    data_dir = tmp_path / "data"
    write_items(data_dir / "items", synthetic_items())
    config, popper_common = common.load_baseline()
    monkeypatch.setattr(config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(popper_common, "DATA_DIR", str(data_dir))
    monkeypatch.setenv("POPPER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    for name in ("HF_TOKEN", "HF_UPLOAD_TOKEN", "APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"):
        monkeypatch.delenv(name, raising=False)
    workdir = tmp_path / "smoke"

    code = job_module.run_smoke(workdir=workdir, workers=1, skip_preflight=True)

    captured = capsys.readouterr()
    assert code == 0 and "SMOKE PASS" in captured.out, captured.out[-3000:] + captured.err[-3000:]
    assert "phase 0: qwen3.5-27b: " in captured.err
    assert "judge canary PASS" in captured.out
    generated = workdir / "generated"
    manifest = json.loads((generated / "manifest.json").read_text(encoding="utf-8"))
    assert (generated / "reference.json").is_file()
    assert {path.name for path in generated.iterdir()} == {*phase0.DATA_FILES, "partial"}
    canary = json.loads((workdir / "judge_canary.json").read_text(encoding="utf-8"))
    assert canary["verdict"] == "PASS" and canary["fake_backend"] is True
    bundle = workdir / "bundle"
    phases = store.experiment_phases(bundle)
    rows = store.final_runs(bundle)
    assert {store.run_phase(row, phases) for row in rows} == {store.LEARN, store.EVALUATE}
    assert {row["data_sha256"] for row in rows} == {manifest["data_sha256"]}
    assert (workdir / f"popper_data_{manifest['data_sha256']}.tar.gz").is_file()
