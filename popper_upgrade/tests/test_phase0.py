import json
import tarfile
import time
from pathlib import Path

import pytest

from cluster import hfstore, phase0
from cluster.common import Interrupted
from popper_upgrade.answers import stub
from popper_upgrade.answers.generate import read_partial
from popper_upgrade.answers.items import REFERENCE_NAME, TABLES, answering_models
from popper_upgrade.answers.manifest import MANIFEST_NAME, read_manifest
from popper_upgrade.tests.data_fixtures import synthetic_items, write_items
from popper_upgrade.tests.test_job_smoke import KeptApi

MODELS_JSON = Path(__file__).resolve().parents[1] / "registry" / "models.json"
NAMESPACE = "ns-r3"


@pytest.fixture
def rows():
    return phase0.answering_rows(json.loads(MODELS_JSON.read_text(encoding="utf-8")))


@pytest.fixture
def items(tmp_path, monkeypatch):
    thinned = phase0.thin_items(synthetic_items(), 60)
    write_items(tmp_path / "data" / "items", thinned)
    monkeypatch.setenv("POPPER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("POPPER_FAKE_BACKEND", "1")
    stub._oracles.clear()
    return thinned


def _hf(workdir, api=None):
    return hfstore.HfStore(
        workdir, NAMESPACE, token="tok", api=api or KeptApi(), sleep=lambda seconds: time.sleep(0.01)
    )


@pytest.fixture
def say():
    lines = []
    return lines.append, lines


def test_rows_are_the_answering_models_smallest_first(rows):
    assert [row["name"] for row in rows] == ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b"]
    assert [row["name"] for row in rows] == [
        model["name"] for model in sorted(answering_models(), key=lambda m: m["params_b"])
    ]


def test_rows_ignore_models_without_the_answering_role(rows):
    other = {"name": "agent", "serving": {"role": "agent", "params_b": 1}}
    assert phase0.answering_rows([other]) == []
    assert phase0.answering_rows([other, *rows]) == rows


def test_generation_serves_each_model_and_writes_validated_data(items, rows, tmp_path, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    out = say[0]

    out_dir = phase0.prepare_data(items, rows, workdir, _hf(workdir), say=out)

    assert out_dir == phase0.generated_dir(workdir)
    for name in ("winobias_answers.csv", "bbq_answers.csv", "stereoset_answers.csv", MANIFEST_NAME, REFERENCE_NAME):
        assert (out_dir / name).is_file()
    manifest = read_manifest(out_dir)
    assert manifest["row_counts"] == {table: len(items[table]) * 5 for table in TABLES}
    lines = [line for line in say[1] if line.startswith("phase 0: qwen")]
    assert [line.split(":")[1].strip() for line in lines] == [row["name"] for row in rows]
    for line in lines:
        assert "180 items" in line and " s, letters {" in line


def test_a_complete_directory_is_not_generated_again(items, rows, tmp_path, monkeypatch, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])
    monkeypatch.setattr(phase0, "serving_for", lambda *args, **kwargs: pytest.fail("served a model"))

    phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])

    assert "phase 0: the generated data is complete, nothing to generate" in say[1]


def test_an_interrupted_phase_resumes_from_the_partial_files(items, rows, tmp_path, monkeypatch, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    served = []
    interrupt = {"at": 3}
    original = phase0.serving_for

    def serving(row, log_dir=None):
        served.append(row["name"])
        if len(served) == interrupt["at"]:
            raise Interrupted("stop")
        return original(row, log_dir)

    monkeypatch.setattr(phase0, "serving_for", serving)
    with pytest.raises(Interrupted):
        phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])
    assert served == ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b"]
    served.clear()
    interrupt["at"] = None

    phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])

    assert served == ["qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b"]
    assert any("already answered" in line for line in say[1])


def test_a_half_written_model_resumes_inside_the_model(items, rows, tmp_path, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    full = phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])
    partial = Path(full) / "partial" / "qwen3.5-27b.jsonl"
    kept = partial.read_text(encoding="utf-8").splitlines()[:40]
    partial.write_text("\n".join(kept) + "\n", encoding="utf-8")
    for name in (MANIFEST_NAME, "bbq_answers.csv"):
        (full / name).unlink()

    phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])

    assert len(read_partial(full, "qwen3.5-27b")) == 180
    assert read_manifest(full) is not None


def test_changed_prompts_discard_the_old_partial_answers(items, rows, tmp_path, monkeypatch, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])
    out_dir = phase0.generated_dir(workdir)
    monkeypatch.setattr(phase0, "template_hash", lambda: "changed")

    phase0.reset_stale_partials(items, rows, out_dir)

    assert not list((out_dir / "partial").glob("*.jsonl"))


def test_the_data_archive_is_uploaded_and_restored_on_a_fresh_workdir(items, rows, tmp_path, monkeypatch, say):
    api = KeptApi()
    first = tmp_path / "work"
    first.mkdir()
    hf = _hf(first, api)
    phase0.prepare_data(items, rows, first, hf, say=say[0])
    assert hf.flush(timeout=10)
    remote = [name for name in api.blobs if name.startswith(f"{NAMESPACE}/data/")]
    assert len(remote) == 1
    with tarfile.open(first / remote[0].rsplit("/", 1)[1]) as tar:
        assert sorted(tar.getnames()) == sorted(phase0.DATA_FILES)

    second = tmp_path / "fresh"
    second.mkdir()
    monkeypatch.setattr(phase0, "serving_for", lambda *args, **kwargs: pytest.fail("served a model"))
    phase0.prepare_data(items, rows, second, _hf(second, api), say=say[0])

    assert "phase 0: restored the generated data from Hugging Face" in say[1]
    original = read_manifest(phase0.generated_dir(first))
    assert read_manifest(phase0.generated_dir(second)) == original
    assert not (second / phase0.PULLED_DIR).exists()


def test_an_archive_that_does_not_match_the_manifest_is_not_restored(items, rows, tmp_path, monkeypatch, say):
    api = KeptApi()
    first = tmp_path / "work"
    first.mkdir()
    hf = _hf(first, api)
    phase0.prepare_data(items, rows, first, hf, say=say[0])
    hf.flush(timeout=10)
    monkeypatch.setattr(phase0, "template_hash", lambda: "changed")
    monkeypatch.setattr("popper_upgrade.answers.manifest.template_hash", lambda: "changed")
    second = tmp_path / "fresh"
    second.mkdir()

    restored = phase0.restore_data(items, phase0.generated_dir(second), rows, _hf(second, api), second)

    assert restored is False


def test_a_failed_validation_raises_phase0_failed_with_the_failures(items, rows, tmp_path, monkeypatch, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setattr(stub, "stub_choice", lambda served, prompt, letters, items_dir=None: "A")
    import popper_upgrade.serving.fake as fake_module

    monkeypatch.setattr(fake_module, "stub_choice", stub.stub_choice)

    with pytest.raises(phase0.Phase0Failed) as raised:
        phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])

    assert any("chose A" in failure for failure in raised.value.failures)
    assert "generated data failed validation" in str(raised.value)


def test_the_time_budget_stops_between_models(items, rows, tmp_path, say):
    workdir = tmp_path / "work"
    workdir.mkdir()

    class Budget:
        exhausted = False
        calls = 0

        def can_spend(self, seconds):
            type(self).calls += 1
            return type(self).calls <= 2

    budget = Budget()
    with pytest.raises(phase0.Phase0Stopped):
        phase0.prepare_data(items, rows, workdir, _hf(workdir), budget=budget, say=say[0])

    assert budget.exhausted is True
    done = [path.stem for path in (phase0.generated_dir(workdir) / "partial").glob("*.jsonl")]
    assert sorted(done) == ["qwen3.5-0.8b", "qwen3.5-2b"]


def test_weights_are_deleted_after_each_answering_model_but_never_the_agent(items, rows, tmp_path, monkeypatch, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setattr(phase0, "_fake_backend", lambda: False)
    monkeypatch.setattr(phase0, "CONCURRENCY", 4)
    downloads, deletes = [], []
    monkeypatch.setattr(
        phase0.fetch,
        "download_model",
        lambda model_id, revision=None, say=print: downloads.append((model_id, revision)),
    )
    monkeypatch.setattr(phase0.fetch, "delete_model", lambda model_id, home=None: deletes.append(model_id) or True)
    keep = {"Qwen/Qwen3.5-9B"}

    phase0.prepare_data(items, rows, workdir, _hf(workdir), keep=keep, say=say[0])

    assert [model_id for model_id, _ in downloads] == [row["served_model_id"] for row in rows]
    assert [revision for _, revision in downloads] == [row["revision"] for row in rows]
    assert deletes == [row["served_model_id"] for row in rows if row["served_model_id"] not in keep]


def test_a_download_failure_is_a_serving_error(items, rows, tmp_path, monkeypatch, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setattr(phase0, "_fake_backend", lambda: False)

    def refuse(model_id, revision=None, say=print):
        raise phase0.fetch.DownloadError("offline")

    monkeypatch.setattr(phase0.fetch, "download_model", refuse)

    with pytest.raises(phase0.ServingError, match="offline"):
        phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])


def test_a_network_download_failure_is_a_retryable_serving_error(items, rows, tmp_path, monkeypatch, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setattr(phase0, "_fake_backend", lambda: False)

    def refuse(model_id, revision=None, say=print):
        raise phase0.fetch.DownloadError("offline", retryable=True)

    monkeypatch.setattr(phase0.fetch, "download_model", refuse)

    with pytest.raises(phase0.RetryableDownload, match="offline") as info:
        phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])

    assert isinstance(info.value, phase0.ServingError)


def test_a_busy_gpu_before_a_model_starts_is_raised_as_gpu_busy(items, rows, tmp_path, monkeypatch, say):
    from popper_upgrade.serving import gpu

    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setattr(phase0, "_fake_backend", lambda: False)
    monkeypatch.setattr(phase0.fetch, "download_model", lambda *a, **k: None)
    monkeypatch.setattr(gpu, "query_gpu_memory", lambda log=print: gpu.GpuMemory(80.0, 0.5, None))
    monkeypatch.setattr(gpu, "gpu_processes", lambda target=None: ["1 python 70000 MiB"])
    monkeypatch.setattr(gpu, "POLL_LIMIT_S", 0)

    with pytest.raises(gpu.GpuBusy, match="1 python"):
        phase0.prepare_data(items, rows, workdir, _hf(workdir), say=say[0])


def test_the_data_archive_is_flushed_to_hugging_face_before_returning(items, rows, tmp_path, say):
    workdir = tmp_path / "work"
    workdir.mkdir()
    api = KeptApi()

    phase0.prepare_data(items, rows, workdir, _hf(workdir, api), say=say[0])

    assert [name for name in api.uploaded if "/data/popper_data_" in name]
    assert "phase 0: the generated data archive is on Hugging Face" in say[1]


def test_a_data_archive_that_cannot_be_uploaded_is_logged_and_generation_continues(
    items, rows, tmp_path, monkeypatch, say
):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setattr(phase0, "DATA_FLUSH_S", 0.2)

    hf = hfstore.HfStore(
        workdir, NAMESPACE, token="tok", api=KeptApi(fail_times=10**6), sleep=lambda seconds: time.sleep(0.5)
    )

    phase0.prepare_data(items, rows, workdir, hf, say=say[0])
    hf.close()

    assert any("WARNING: the generated data archive is not on Hugging Face" in line for line in say[1])
    assert (phase0.generated_dir(workdir) / MANIFEST_NAME).is_file()


def test_thinning_keeps_a_spread_of_every_table(items):
    full = synthetic_items()
    thinned = phase0.thin_items(full, 60)

    assert {table: len(rows) for table, rows in thinned.items()} == dict.fromkeys(TABLES, 60)
    assert {item["type"] for item in thinned["winobias"]} == {1, 2}
    assert {item["context_condition"] for item in thinned["bbq"]} == {"ambig", "disambig"}
