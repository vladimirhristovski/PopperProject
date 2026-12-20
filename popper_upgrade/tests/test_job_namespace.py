import json
from pathlib import Path

JOB = Path(__file__).resolve().parents[2] / "cluster" / "jobs" / "qwen-large"
BROKEN_ROUND = "7957de90-c739-415e-8ded-a08a91703afe"
ROUND_ONE = BROKEN_ROUND
ROUND_TWO = f"{BROKEN_ROUND}-r2"


def test_qwen_job_pushes_to_a_new_namespace_and_never_restores_an_earlier_round():
    job = json.loads((JOB / "job.json").read_text(encoding="utf-8"))
    snapshot = json.loads((JOB / "snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["snapshot_id"] != BROKEN_ROUND
    assert job.get("hf_namespace")
    assert job["hf_namespace"] != ROUND_ONE
    assert job["hf_namespace"] != ROUND_TWO
    assert job["hf_namespace"].startswith(BROKEN_ROUND)
    assert job["hf_namespace"] == f"{BROKEN_ROUND}-r3"
