import json
from pathlib import Path

from popper.utils import get_llm

from popper_upgrade.llm import ensure_local_llm_api_key
from popper_upgrade.models import attach_serving
from popper_upgrade.reviewer.reviewer import Reviewer
from popper_upgrade.skills.curator import SkillCurator
from popper_upgrade.tests.stub_openai import StubOpenAI

REGISTRY = Path(__file__).parent.parent / "registry" / "models.json"


def test_popper_curator_and_reviewer_requests_all_leave_with_the_registry_sampling():
    row = next(entry for entry in json.loads(REGISTRY.read_text(encoding="utf-8")) if entry["name"] == "qwen-large")
    name = row["served_model_id"]
    stub = StubOpenAI('{"reason": "r", "reasoning": "r", "approved": true}')
    try:
        with attach_serving(row, upstream_port=stub.port) as counter:
            port = counter.port
            ensure_local_llm_api_key(port)
            get_llm(name, temperature=0.0, port=port, api_key="EMPTY").invoke("code")
            curator = SkillCurator(name, port=port, guided=True)
            for chain in (curator._chain, curator._run_chain):
                try:
                    chain.invoke({"input": "skill"})
                except ValueError:
                    pass
            Reviewer(name, port=port, guided=True).review("hypothesis", "proposal", [])
    finally:
        stub.close()

    overrides = row["request_overrides"]
    expected = {**overrides["set"], "max_tokens": overrides["max_output_tokens"]}
    bodies = [request["body"] for request in stub.requests]
    assert len(bodies) == 4
    assert [{key: body.get(key) for key in expected} for body in bodies] == [expected] * 4
