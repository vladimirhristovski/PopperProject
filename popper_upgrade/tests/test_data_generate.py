import pytest

from popper_upgrade.answers.generate import GenerationError, ask, generate_model, partial_path, read_partial
from popper_upgrade.answers.items import ITEM_KEYS
from popper_upgrade.answers.prompts import build_question
from popper_upgrade.tests.data_fixtures import synthetic_items
from popper_upgrade.tests.stub_openai import StubOpenAI


@pytest.fixture
def small_items():
    items = synthetic_items()
    return {table: rows[:3] for table, rows in items.items()}


@pytest.fixture
def stub():
    server = StubOpenAI("A")
    yield server
    server.close()


def _generate(stub, items, out_dir, **kwargs):
    return generate_model(
        "qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B", items, out_dir, f"http://127.0.0.1:{stub.port}/v1", retry_delay=0, **kwargs
    )


def test_requests_carry_guided_choice_thinking_off_and_temperature_zero(stub, small_items, tmp_path):
    _generate(stub, small_items, tmp_path, concurrency=4)

    assert len(stub.requests) == 9
    expected = {build_question(table, item)["prompt"] for table, rows in small_items.items() for item in rows}
    seen = set()
    for request in stub.requests:
        body = request["body"]
        assert request["path"].endswith("/chat/completions")
        assert body["model"] == "Qwen/Qwen3.5-0.8B"
        assert body["temperature"] == 0
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["structured_outputs"]["choice"] in (["A", "B"], ["A", "B", "C"])
        assert len(body["messages"]) == 1
        seen.add(body["messages"][0]["content"])
    assert seen == expected


def test_partial_results_are_written_per_model_and_keyed_by_table_and_item(stub, small_items, tmp_path):
    summary = _generate(stub, small_items, tmp_path)

    assert summary == {"model": "qwen3.5-0.8b", "answered": 9, "resumed": 0, "total": 9}
    answers = read_partial(tmp_path, "qwen3.5-0.8b")
    assert len(answers) == 9
    assert {answers[("bbq", str(item["example_id"]))] for item in small_items["bbq"]} == {"A"}
    assert partial_path(tmp_path, "qwen3.5-0.8b").parent.name == "partial"


def test_a_restart_resumes_and_asks_only_for_missing_items(stub, small_items, tmp_path):
    _generate(stub, small_items, tmp_path)
    path = partial_path(tmp_path, "qwen3.5-0.8b")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:5]) + "\n" + lines[5][:10], encoding="utf-8")
    stub.requests.clear()

    summary = _generate(stub, small_items, tmp_path)

    assert summary["resumed"] == 5
    assert summary["answered"] == 4
    assert len(stub.requests) == 4
    assert len(read_partial(tmp_path, "qwen3.5-0.8b")) == 9
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_nothing_is_requested_when_every_item_is_answered(stub, small_items, tmp_path):
    _generate(stub, small_items, tmp_path)
    stub.requests.clear()

    summary = _generate(stub, small_items, tmp_path)

    assert summary["answered"] == 0
    assert stub.requests == []


def test_an_answer_outside_the_choice_fails_after_retries(stub, small_items, tmp_path):
    stub.content = "Z"

    with pytest.raises(GenerationError, match="unexpected answer 'Z'"):
        _generate(stub, small_items, tmp_path)

    assert len(read_partial(tmp_path, "qwen3.5-0.8b")) == 0
    assert len(stub.requests) >= 3


def test_ask_retries_a_transport_error_then_succeeds():
    class Client:
        calls = 0

        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    Client.calls += 1
                    if Client.calls < 3:
                        raise ConnectionError("down")
                    message = type("M", (), {"content": " B\n"})()
                    return type("R", (), {"choices": [type("C", (), {"message": message})()]})()

    question = {"prompt": "p", "letters": "AB"}

    assert ask(Client, "m", question, retry_delay=0) == "B"
    assert Client.calls == 3


def test_item_keys_cover_every_table(small_items):
    assert set(ITEM_KEYS) == set(small_items)
