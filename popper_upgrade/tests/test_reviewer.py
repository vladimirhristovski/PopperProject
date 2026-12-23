import json
import os

import pytest

import popper_upgrade.llm as llm_module
import popper_upgrade.reviewer.reviewer as reviewer_module
from popper_upgrade.reviewer.gate import ReviewGate
from popper_upgrade.reviewer.reviewer import Reviewer, ReviewVerdict
from popper_upgrade.tests.stub_openai import StubOpenAI


class _FakeChain:
    def __init__(self, output):
        self._output = output
        self.calls = []

    def invoke(self, inputs):
        self.calls.append(inputs)
        return self._output


class _FakeModel:
    def __init__(self, verdict):
        self._verdict = verdict
        self.chain = None

    def with_structured_output(self, schema):
        self.chain = _FakeChain(self._verdict)
        return self.chain


class _FakePromptTemplate:
    def __or__(self, other):
        return other


def _patch_reviewer_dependencies(monkeypatch, model):
    monkeypatch.setattr(llm_module, "get_llm", lambda llm, port=None, api_key="EMPTY": model)
    monkeypatch.setattr(
        reviewer_module.ChatPromptTemplate,
        "from_messages",
        staticmethod(lambda messages: _FakePromptTemplate()),
    )


def test_review_returns_approved_and_reasoning(monkeypatch):
    verdict = ReviewVerdict(approved=True, reasoning="satisfies all four criteria")
    model = _FakeModel(verdict)
    _patch_reviewer_dependencies(monkeypatch, model)

    reviewer = Reviewer(llm="claude-sonnet-4-5")
    approved, reasoning = reviewer.review("main hypothesis", "proposed test", ["prior test A"])

    assert approved is True
    assert reasoning == "satisfies all four criteria"
    call = model.chain.calls[0]
    assert "main hypothesis" in call["input"]
    assert "proposed test" in call["input"]
    assert "prior test A" in call["input"]


def test_review_defaults_test_results_text_when_none(monkeypatch):
    verdict = ReviewVerdict(approved=False, reasoning="redundant")
    model = _FakeModel(verdict)
    _patch_reviewer_dependencies(monkeypatch, model)

    reviewer = Reviewer(llm="claude-sonnet-4-5")
    approved, _ = reviewer.review("main hypothesis", "proposed test", [])

    assert approved is False
    assert "None yet." in model.chain.calls[0]["input"]


def test_init_sets_openai_api_key_when_port_given(monkeypatch):
    model = _FakeModel(ReviewVerdict(approved=True, reasoning="ok"))
    _patch_reviewer_dependencies(monkeypatch, model)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    Reviewer(llm="llama3.1:8b", port=11434, api_key="EMPTY")

    assert os.environ["OPENAI_API_KEY"] == "EMPTY"


def test_init_does_not_touch_api_key_without_port(monkeypatch):
    model = _FakeModel(ReviewVerdict(approved=True, reasoning="ok"))
    _patch_reviewer_dependencies(monkeypatch, model)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    Reviewer(llm="claude-sonnet-4-5")

    assert "OPENAI_API_KEY" not in os.environ


class _FakeRealAgent:
    def __init__(self, proposals):
        self._proposals = iter(proposals)
        self.existing_tests = []
        self.failed_tests = []

    def go(self, main_hypothesis, test_results=None, log=None):
        return next(self._proposals)


def test_reviewer_never_receives_test_statistics(monkeypatch):
    model = _FakeModel(ReviewVerdict(approved=True, reasoning="ok"))
    _patch_reviewer_dependencies(monkeypatch, model)
    gate = ReviewGate(_FakeRealAgent(["P"]), Reviewer("claude-sonnet-4-5"))

    gate.go("H", "------- Round 1 ------- \n Falsification Test: T \n test statistics: 0.003", {})

    sent = model.chain.calls[0]["input"]
    assert "test statistics" not in sent
    assert "0.003" not in sent
    assert "Falsification Test: T" not in sent


def test_review_lists_prior_designs_under_session_heading(monkeypatch):
    model = _FakeModel(ReviewVerdict(approved=True, reasoning="ok"))
    _patch_reviewer_dependencies(monkeypatch, model)

    Reviewer("claude-sonnet-4-5").review("H", "P", ["D1", "D2"])

    sent = model.chain.calls[0]["input"]
    assert "Tests already run or attempted in this session" in sent
    assert "Designs already proposed" not in sent
    assert "- D1\n- D2" in sent


def test_prompt_calibrates_relevance_redundancy_and_confounding():
    prompt = " ".join(reviewer_module.REVIEWER_SYSTEM_PROMPT.split())

    assert "strictly" not in prompt
    assert "follows from the main hypothesis" in prompt
    assert "a clear failure of the sub-test counts as evidence against the main hypothesis" in prompt
    assert "not logical equivalence" in prompt
    assert "duplicates a test already run or already failed to run in this session" in prompt
    assert "a revision of a design rejected earlier in this session is not redundant" in prompt
    assert "an obvious alternative explanation the design ignores and could easily control" in prompt
    assert "Reject only when a criterion is clearly violated" in prompt
    assert "uninformative or misleading" in prompt
    assert "minor imperfections" in prompt and "reasoning, not a rejection" in prompt
    assert "state the specific change that would make the design acceptable" in prompt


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


def test_guided_reviewer_sends_a_json_schema_request_without_tools(stub):
    server = stub(json.dumps({"approved": True, "reasoning": "fine"}))

    approved, reasoning = Reviewer("qwen-x", port=server.port, guided=True).review("H", "P", [])

    [request] = server.requests
    body = request["body"]
    assert (approved, reasoning) == (True, "fine")
    assert "tools" not in body and "tool_choice" not in body
    assert body["response_format"]["type"] == "json_schema"
    assert "reasoning" in body["response_format"]["json_schema"]["schema"]["properties"]


def test_review_includes_the_data_description(monkeypatch):
    model = _FakeModel(ReviewVerdict(approved=True, reasoning="ok"))
    _patch_reviewer_dependencies(monkeypatch, model)

    Reviewer("claude-sonnet-4-5").review("H", "P", [], data="df_x: columns a, b")

    sent = model.chain.calls[0]["input"]
    assert "df_x: columns a, b" in sent
    assert sent.index("Main hypothesis") < sent.index("df_x") < sent.index("Proposed falsification test")


def test_review_without_data_adds_no_data_section(monkeypatch):
    model = _FakeModel(ReviewVerdict(approved=True, reasoning="ok"))
    _patch_reviewer_dependencies(monkeypatch, model)

    Reviewer("claude-sonnet-4-5").review("H", "P", [])

    assert "Description of the available data" not in model.chain.calls[0]["input"]


def test_reviewer_exposes_its_prompt_text(monkeypatch):
    _patch_reviewer_dependencies(monkeypatch, _FakeModel(ReviewVerdict(approved=True, reasoning="ok")))

    assert Reviewer("claude-sonnet-4-5").prompt_text == reviewer_module.REVIEWER_SYSTEM_PROMPT


def test_gate_hands_the_real_agents_data_to_the_reviewer(monkeypatch):
    model = _FakeModel(ReviewVerdict(approved=True, reasoning="ok"))
    _patch_reviewer_dependencies(monkeypatch, model)
    real = _FakeRealAgent(["P"])
    real.data = "df_wino: pronoun_gender, chosen_option"

    ReviewGate(real, Reviewer("claude-sonnet-4-5")).go("H", "base", {})

    assert "df_wino: pronoun_gender, chosen_option" in model.chain.calls[0]["input"]


def test_guided_json_makes_the_reviewer_reason_before_deciding():
    from popper_upgrade.reviewer.reviewer import ReviewVerdict

    assert list(ReviewVerdict.model_json_schema()["properties"]) == ["reasoning", "approved"]
