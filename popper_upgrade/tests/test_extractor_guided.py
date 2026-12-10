import json

import pytest
from pydantic import ValidationError

from popper_upgrade.skills.extractor import SkillExtractor
from popper_upgrade.tests.stub_openai import StubOpenAI

SKILL = {"applicability": "two groups", "design_template": "compare means", "preconditions": "independent samples"}


@pytest.fixture
def stub():
    servers = []

    def make(content):
        server = StubOpenAI(content)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


def test_unguided_qwen_reply_without_the_skills_wrapper_fails_validation(stub):
    reply = {"type": "tool_calls", "content": [{"name": "ExtractedSkills", "id": "c1", "arguments": SKILL}]}
    server = stub(json.dumps(reply))

    with pytest.raises(ValidationError, match=r"ExtractedSkills\nskills\n  Field required"):
        SkillExtractor("qwen-x", port=server.port, guided=False).extract(["design"], "H", "d", [], None)

    assert "response_format" not in server.requests[0]["body"]


def test_guided_request_carries_the_json_schema_and_no_tools(stub, capsys):
    server = stub(json.dumps({"skills": [SKILL]}))

    [skill] = SkillExtractor("qwen-x", port=server.port, guided=True).extract(["design"], "H", "d", [], "run-1")

    [request] = server.requests
    body = request["body"]
    print(json.dumps(body, indent=2))
    assert request["path"] == "/v1/chat/completions"
    assert body["model"] == "qwen-x"
    assert body["temperature"] == 0.7
    assert "tools" not in body
    assert "tool_choice" not in body
    assert body["response_format"]["type"] == "json_schema"
    schema = body["response_format"]["json_schema"]["schema"]
    assert "skills" in schema["properties"]
    assert (skill.applicability, skill.design_template, skill.source_run_id) == ("two groups", "compare means", "run-1")
    assert skill.approved is None
