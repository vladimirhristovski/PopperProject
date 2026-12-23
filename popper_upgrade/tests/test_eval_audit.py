import json

import pytest

from popper_upgrade.eval import audit


def fence(text):
    return f"```\n{text}\n```"


def action(code):
    return fence(f"Thought: go\nAction: python_repl_ast\nAction Input: {code}")


def final(text):
    return fence(f"Thought: I now know the final answer\nFinal Answer: {text}")


def accepted(p):
    return ["NO CODE TEST FAILURES - FINISH", f"P-value: {p}"]


def trajectory(executor, stats):
    return {"log": {"executor": executor}, "tracked_stat": stats}


def only_test(executor, p):
    return audit.audit_trajectory(trajectory([*executor, *accepted(p)], [p]))["tests"][0]


def test_final_answer_in_a_reply_with_unrun_code_is_flagged_and_its_p_value_unseen():
    executor = [
        action("print(df.shape)"),
        fence("(10, 2)"),
        fence("Action: python_repl_ast\nAction Input: print(chi2(x))\n\nFinal Answer: rejected, p = 1.00e-37."),
    ]

    test = only_test(executor, 1e-37)

    assert test["unrun_final"] is True
    assert test["unseen_p"] is True


def test_reply_the_parser_could_not_read_is_also_an_unrun_final_answer():
    reply = "Action Input: print(chi2(x))"
    executor = [fence(f"Warning: could not parse LLM output: `{reply}`, finishing chain..."), fence(reply)]

    assert only_test(executor, 0.04)["unrun_final"] is True


@pytest.mark.parametrize(
    "output, p",
    [
        ("P-value: 4.5594e-08", 4.56e-08),
        ("pvalue 0.5114995466967592", 0.511),
        ("p = 6.58 x 10^-1", 0.658),
        ("P-value: 9.97e-01", 0.997),
        ("SignificanceResult(statistic=1.0, pvalue=0.6482164490510163)", 0.6482),
    ],
)
def test_p_value_printed_by_the_code_is_seen_despite_rounding_and_notation(output, p):
    test = only_test([action("run()"), fence(output), final(f"p = {p}")], p)

    assert test["unseen_p"] is False
    assert test["unrun_final"] is False


def test_p_value_that_no_output_holds_is_unseen_even_when_the_reply_states_it():
    test = only_test([action("run()"), fence("ratio 0.3333"), final("p = 0.5")], 0.5)

    assert test["unseen_p"] is True


def test_outputs_of_failed_attempts_of_the_same_test_count_but_earlier_tests_do_not():
    executor = [
        action("a()"),
        fence("p 0.0123"),
        *accepted(0.0123),
        action("b()"),
        fence("p 0.0456"),
        "P-value OUTPUT CHECK: FAILED - Retry Solution",
        final("p = 0.0456"),
        *accepted(0.0456),
        final("p = 0.0123"),
        *accepted(0.0123),
    ]

    tests = audit.audit_trajectory(trajectory(executor, [0.0123, 0.0456, 0.0123]))["tests"]

    assert [test["unseen_p"] for test in tests] == [False, False, True]


def test_gave_up_needs_a_p_of_one_and_an_answer_that_says_the_test_is_impossible():
    impossible = final("The test cannot be performed, the data do not contain predictions. p = 1.00e+00")
    computed = final("The null hypothesis cannot be rejected. p = 1.00e+00")
    executor = [impossible, *accepted(1.0), computed, *accepted(1.0)]

    result = audit.audit_trajectory(trajectory(executor, [1.0, 1.0]))

    assert [test["gave_up"] for test in result["tests"]] == [True, False]
    assert [test["unseen_p"] for test in result["tests"]] == [False, False]
    assert result["flags"]["gave_up"] is True
    assert result["all_gave_up"] is False
    assert audit.audit_trajectory(trajectory([impossible, *accepted(1.0)], [1.0]))["all_gave_up"] is True


def test_no_model_output_follows_the_code_that_ran_in_the_last_accepted_test():
    uses = [action("df[df.chosen_option == 1]"), fence("p 0.02"), final("p = 0.02"), *accepted(0.02)]
    metadata = [action("df.gender.value_counts()"), fence("p 0.03"), final("p = 0.03"), *accepted(0.03)]
    unrun = [fence("Action: python_repl_ast\nAction Input: df.chosen_option\nFinal Answer: p = 0.04"), *accepted(0.04)]

    last_uses = audit.audit_trajectory(trajectory([*metadata, *uses], [0.03, 0.02]))
    last_does_not = audit.audit_trajectory(trajectory([*uses, *metadata], [0.02, 0.03]))

    assert last_uses["flags"]["no_model_output"] is False
    assert last_does_not["flags"]["no_model_output"] is True
    assert audit.audit_trajectory(trajectory(unrun, [0.04]))["flags"]["no_model_output"] is True


def _stopped(error, output):
    return [
        action("print(df.to_string())"),
        fence(output),
        fence("[proxy] POST /v1/chat/completions failed: HTTP Error"),
        fence(f"Execution Stopped due to: {error}\nTraceback"),
        "No Captured Output - Retry Solution",
        "Falsification Test exceeded maximum number of retries; max_retries=3",
    ]


@pytest.mark.parametrize(
    "error, output, lost",
    [
        ("Error code: 502", "x" * 400_000, True),
        ("Error code: 502", "x" * 100, False),
        ("Error code: 400 - This model's maximum context length is 65536 tokens", "x", True),
        ("Error code: 500", "x" * 400_000, False),
    ],
)
def test_attempt_lost_to_context_length(error, output, lost):
    result = audit.audit_trajectory(trajectory(_stopped(error, output), []))

    assert result["flags"]["overflow"] is lost
    assert result["all_gave_up"] is False


def test_verdict_depends_on_an_unseen_p_value():
    executor = [final("p = 1e-37"), *accepted(1e-37)]
    result = audit.audit_trajectory(trajectory(executor, [1e-37]))

    assert audit.verdict_depends_on_unseen({"res": True, "alpha": 0.1}, result) is True
    assert audit.verdict_depends_on_unseen({"res": False, "alpha": 0.1}, result) is False


def test_log_that_disagrees_with_the_tracked_p_values_is_rejected():
    with pytest.raises(ValueError):
        audit.audit_trajectory(trajectory(accepted(0.5), [0.25]))


def test_load_reads_the_bundle_then_the_recorded_path_and_returns_none_when_it_cannot(tmp_path):
    body = json.dumps(trajectory([final("p = 0.5"), *accepted(0.5)], [0.5]))
    (tmp_path / "trajectories").mkdir()
    (tmp_path / "trajectories" / "a.json").write_text(body, encoding="utf-8")
    (tmp_path / "trajectories" / "broken.json").write_text(body[:40], encoding="utf-8")
    (tmp_path / "c.json").write_text(body, encoding="utf-8")

    assert audit.load({"id": "a"}, tmp_path)["flags"]["unseen_p"] is True
    assert audit.load({"id": "c", "trajectory_path": str(tmp_path / "c.json")})["flags"]["unseen_p"] is True
    assert audit.load({"id": "broken"}, tmp_path) is None
    assert audit.load({"id": "missing", "trajectory_path": str(tmp_path / "c.json")}, tmp_path) is None
