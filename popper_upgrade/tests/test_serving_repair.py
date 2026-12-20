import json
import re
from pathlib import Path

import pytest
from popper.llm.utils import parse_llm_output

from popper_upgrade.serving.repair import repair_chat_body, repair_content, repair_json_escapes

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "qwen_latex_tool_calls.json").read_text(encoding="utf-8"))
LATEX_WORD = re.compile(r"(?<!\\)\\[a-z][a-z]+")


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\ge", r"\\ge"),
        (r"\theta", r"\\theta"),
        (r"\neq", r"\\neq"),
        (r"\times \frac \rho \beta \bar", r"\\times \\frac \\rho \\beta \\bar"),
        (r"\approx", r"\\approx"),
        (r"\underline", r"\\underline"),
        (r"\u00e9", r"\u00e9"),
        (r"a\nb", r"a\nb"),
        (r"a\nand the", r"a\nand the"),
        (r"\nu \nabla \rho \tau \rightarrow", r"\\nu \\nabla \\rho \\tau \\rightarrow"),
        (r"a\nB", r"a\nB"),
        (r"a\n", r"a\n"),
        (r"a\n1", r"a\n1"),
        (r"\\theta", r"\\theta"),
        (r"\"quoted\"", r"\"quoted\""),
        (r"a\/b", r"a\/b"),
        ("tail\\", "tail\\\\"),
    ],
)
def test_repair_json_escapes(raw, expected):
    assert repair_json_escapes(raw) == expected


def test_valid_json_is_left_untouched():
    text = json.dumps({"a": 'line\nBreak \\ge "q" \t tab é'})

    assert repair_json_escapes(text) == text


def test_fixtures_are_the_six_real_failures():
    assert len(FIXTURES) == 6
    for text in FIXTURES:
        with pytest.raises(ValueError, match="Invalid"):
            json.loads(re.sub(r",\s*(\}|\])", r"\1", text))


@pytest.mark.parametrize("index", range(6))
def test_popper_parses_every_real_failure_after_repair(index, capsys):
    raw = FIXTURES[index]
    llm_output = "Scratchpad before the call.\n" + raw
    stock_failed = False
    try:
        parse_llm_output(llm_output)
    except ValueError:
        stock_failed = True
    assert stock_failed

    scratchpad, parsed = parse_llm_output(repair_content(llm_output))

    assert scratchpad == "Scratchpad before the call.\n"
    assert parsed["type"] == "tool_calls"
    assert parsed["content"]
    decoded = "\n".join(_strings(parsed))
    for word in set(LATEX_WORD.findall(raw)):
        assert word in decoded


def test_decoded_latex_text_is_preserved():
    ge = next(text for text in FIXTURES if r"\ge" in text)
    _, parsed = parse_llm_output(repair_content(ge))
    decoded = "\n".join(_strings(parsed))

    assert "\\ge" in decoded

    tilde = next(text for text in FIXTURES if r"\tilde" in text)
    _, parsed = parse_llm_output(repair_content(tilde))
    decoded = "\n".join(_strings(parsed))

    assert "\\tilde" in decoded
    assert "\\frac" in decoded
    assert "\t" not in decoded


def test_a_real_newline_before_a_capital_stays_a_newline():
    text = next(text for text in FIXTURES if r"\nUnlike" in text)
    _, parsed = parse_llm_output(repair_content(text))
    decoded = "\n".join(_strings(parsed))

    assert "\nUnlike" in decoded
    assert r"\nUnlike" not in decoded


def test_repair_chat_body_fixes_content_and_tool_call_arguments():
    body = json.dumps(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "note \\theta\n" + FIXTURES[1],
                        "tool_calls": [{"function": {"name": "f", "arguments": '{"x": "$\\\\beta \\ge 1$ \\theta"}'}}],
                    },
                }
            ],
            "usage": {"prompt_tokens": 1},
        }
    ).encode()

    data = json.loads(repair_chat_body(body))
    message = data["choices"][0]["message"]

    assert message["content"].startswith("note \\theta\n")
    _, parsed = parse_llm_output(message["content"])
    assert parsed["type"] == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["x"] == "$\\beta \\ge 1$ \\theta"
    assert data["usage"] == {"prompt_tokens": 1}


@pytest.mark.parametrize(
    "body",
    [b"data: x", b"not json", b'{"choices": []}', b'{"choices": [{"message": {"content": null}}]}', b"[]", b"{}"],
)
def test_repair_chat_body_returns_other_bodies_byte_identical(body):
    assert repair_chat_body(body) is body


def test_text_message_json_is_repaired():
    content = 'before {"type": "text_message", "content": "so \\ge holds"} after'

    _, parsed = parse_llm_output(repair_content(content))

    assert parsed == {"type": "text_message", "content": "so \\ge holds"}


def test_valid_json_with_a_newline_before_a_lowercase_word_is_byte_identical():
    span = '{"type": "tool_calls", "content": [{"name": "f", "arguments": {"t": "first\\nand the \\theta"}}]}'
    content = "scratch \\theta\n" + span

    assert repair_content(content) is content

    body = json.dumps(
        {
            "choices": [
                {"message": {"content": content, "tool_calls": [{"function": {"arguments": '{"x": "a\\nand b"}'}}]}}
            ]
        }
    ).encode()
    assert repair_chat_body(body) is body


def test_failing_span_keeps_a_newline_and_preserves_latex():
    text = r"$\theta \ge 0$\nand then\nThe end"
    span = '{"type": "tool_calls", "content": [{"name": "f", "arguments": {"t": "' + text + '"}}]}'

    _, parsed = parse_llm_output(repair_content(span))

    assert parsed["content"][0]["arguments"]["t"] == "$\\theta \\ge 0$\nand then\nThe end"


def test_arguments_are_repaired_only_when_they_fail_to_parse():
    valid = r'{"x": "a\nand b \theta"}'
    invalid = r'{"x": "a\nand b \theta \ge"}'
    tool_calls = [{"function": {"arguments": valid}}, {"function": {"arguments": invalid}}]
    body = json.dumps({"choices": [{"message": {"tool_calls": tool_calls}}]}).encode()

    calls = json.loads(repair_chat_body(body))["choices"][0]["message"]["tool_calls"]

    assert calls[0]["function"]["arguments"] == valid
    assert json.loads(calls[1]["function"]["arguments"])["x"] == "a\nand b \\theta \\ge"


@pytest.mark.parametrize(
    "command",
    [
        "boxed",
        "bm",
        "bigstar",
        "bigcirc",
        "boxplus",
        "textcolor",
        "textsc",
        "textup",
        "textnormal",
        "textsuperscript",
        "textbackslash",
        "tfrac",
        "rm",
        "rmfamily",
        "rightharpoonup",
        "rVert",
        "rvert",
        "raisebox",
        "ref",
        "nleftarrow",
        "napprox",
        "nonumber",
        "normalsize",
        "notag",
        "nsubset",
        "nvdash",
        "frak",
        "frown",
        "fcolorbox",
        "footnote",
        "fontsize",
    ],
)
def test_more_latex_commands_keep_their_backslash(command):
    raw = rf"x \{command}{{a}} y"

    assert repair_json_escapes(raw) == rf"x \\{command}{{a}} y"


def _tool_calls(arguments, tail="]\n}"):
    head = '{"type": "tool_calls", "content": [{"name": "relevance_subhypothesis", "id": "call_1", "arguments": '
    return head + arguments + tail


def test_missing_closer_before_the_list_end_is_inserted():
    broken = _tool_calls('{"main": "h", "score": 0.5}', tail="]\n}")
    assert broken.count("{") - broken.count("}") == 1

    repaired = repair_content("scratch\n" + broken)
    scratchpad, parsed = parse_llm_output(repaired)

    assert scratchpad == "scratch\n"
    assert parsed["content"][0]["arguments"] == {"main": "h", "score": 0.5}


def test_missing_closers_at_the_end_are_appended():
    broken = _tool_calls('{"main": "h", "score": 0.5', tail="")

    _, parsed = parse_llm_output(repair_content("scratch\n" + broken))

    assert parsed["content"][0]["arguments"] == {"main": "h", "score": 0.5}


def test_closers_inside_strings_do_not_count():
    broken = _tool_calls('{"main": "a } ] \\" { [ b", "score": 1}', tail="]\n}")

    _, parsed = parse_llm_output(repair_content(broken))

    assert parsed["content"][0]["arguments"]["main"] == 'a } ] " { [ b'


def test_closing_and_escape_repair_combine():
    broken = _tool_calls('{"main": "$\\theta \\ge 1$"}', tail="]\n}")

    _, parsed = parse_llm_output(repair_content(broken))

    assert parsed["content"][0]["arguments"]["main"] == "$\\theta \\ge 1$"


def test_text_after_the_balanced_call_is_kept_verbatim():
    broken = _tool_calls('{"main": "h"', tail="}\n]\n}") + "\ntrailing \\q text"

    repaired = repair_content(broken)

    assert repaired.endswith("\ntrailing \\q text")


@pytest.mark.parametrize(
    "broken",
    [
        '{"type": "tool_calls", "content": [{"name": "x", "arguments": {"a": "unterminated}]}',
        '{"type": "tool_calls", "content": [{"name": "x", "arguments": {"a": 1}}]}}}',
        '{"type": "tool_calls", "content": [{"name": "x" "arguments": {"a": 1}}]}',
    ],
)
def test_unfixable_spans_are_returned_unchanged(broken):
    assert repair_content(broken) == broken


def test_valid_content_stays_byte_identical():
    valid = '{"type": "tool_calls", "content": [{"name": "x", "arguments": {"a": 1}}]}'

    assert repair_content(valid) is valid


def test_truncated_tool_call_arguments_in_the_body_are_closed():
    call = {"function": {"name": "f", "arguments": '{"a": [1, 2'}}
    body = json.dumps({"choices": [{"message": {"content": None, "tool_calls": [call]}}]}).encode()

    data = json.loads(repair_chat_body(body))

    assert json.loads(data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"a": [1, 2]}
