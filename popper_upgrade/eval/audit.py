import json
import math
import re
from pathlib import Path

FLAGS = ("unrun_final", "unseen_p", "gave_up", "no_model_output", "overflow")
TRAJECTORIES = "trajectories"
MODEL_COLUMN = "chosen_option"
OVERFLOW_CHARS = 150_000
FENCE = "```"
ACCEPTED = "P-value: "
FINISHED = "NO CODE TEST FAILURES - FINISH"
EXHAUSTED = "Falsification Test exceeded maximum number of retries"
STOPPED = "Execution Stopped due to"
FAILED = "Falsification Test failed with the following error"
PARSE_WARNING = "Warning: could not parse LLM output:"
PROXY_LINE = "[proxy]"
NOISE = (PROXY_LINE, PARSE_WARNING, STOPPED, "INFO:", "WARNING:")
ACTION = re.compile(r"Action\s*\d*\s*:(.*?)\nAction\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)", re.DOTALL)
ACTION_INPUT = re.compile(r"Action\s*\d*\s*Input\s*\d*\s*:")
REPLY_START = re.compile(r"\s*(Thought|Action|Final Answer)\s*:")
IMPOSSIBLE = re.compile(
    r"(cannot|can not|could not|unable to) (be )?"
    r"(perform|conduct|calculat|comput|execut|implement|carr|run\b|test|evaluat|determin|obtain|deriv|generat)|"
    r"impossible|infeasible|not feasible|not possible to (?!reject)|no valid p[- ]?value|insufficient data|"
    r"(does|do) not (contain|include|have|provide)(?! (any |enough |sufficient |strong )?(evidence|support))|"
    r"not (present|available|contained|included)|\blacks\b|"
    r"\bmissing\b|no (information|data|column)",
    re.IGNORECASE,
)
CONTEXT_LENGTH = re.compile(r"maximum context length|context_length_exceeded|prompt is too long", re.IGNORECASE)
REFUSED = re.compile(r"Error code: (400|413|502)\b")
NUMBER = re.compile(r"(?<![\w.])(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
TIMES_TEN = re.compile(r"(\d)\s*[x×*]\s*10\s*\^?\s*[({]?\s*([-−]\s*\d+)\s*[)}]?")


def _unfence(entry):
    entry = str(entry)
    if not entry.startswith(FENCE):
        return entry, False
    return entry[len(FENCE):].removesuffix(FENCE).strip("\n"), True


def _split_tests(executor):
    tests, attempts, attempt = [], [], []
    for raw in executor:
        text, fenced = _unfence(raw)
        if fenced:
            attempt.append(text)
        elif text.startswith(ACCEPTED):
            tests.append(([*attempts, attempt], float(text[len(ACCEPTED):])))
            attempts, attempt = [], []
        elif text.startswith(EXHAUSTED):
            tests.append(([*attempts, attempt] if attempt else attempts, None))
            attempts, attempt = [], []
        elif text != FINISHED:
            attempts.append([*attempt, text])
            attempt = []
    if attempt or attempts:
        tests.append(([*attempts, attempt] if attempt else attempts, None))
    return tests


def _replay(attempt):
    outputs, code, reply, executed, pending = [], [], None, False, False
    for text in attempt:
        if pending:
            if text.startswith(PROXY_LINE):
                continue
            pending = False
            if not REPLY_START.match(text):
                outputs.append(text)
                continue
        if text.startswith(NOISE):
            continue
        action = None if "Final Answer:" in text else ACTION.search(text)
        reply, executed = text, action is not None
        if executed:
            code.append(action.group(2))
            pending = True
    return outputs, code, reply, executed


def _tolerance(p):
    digits = repr(float(p)).split("e")[0].replace(".", "").lstrip("0").rstrip("0")
    return 10.0 ** (math.floor(math.log10(p)) - max(len(digits), 2) + 1)


def _printed(p, outputs):
    tolerance = _tolerance(p) if p > 0 else 0.0
    for output in outputs:
        text = TIMES_TEN.sub(lambda m: f"{m[1]}e{m[2].replace('−', '-').replace(' ', '')}", output)
        for token in NUMBER.findall(text):
            if abs(float(token) - p) <= tolerance * (1 - 1e-9):
                return True
    return False


def _overflowed(attempt):
    for text in attempt:
        if not text.lstrip().startswith((STOPPED, FAILED)):
            continue
        if CONTEXT_LENGTH.search(text):
            return True
        if REFUSED.search(text) and sum(map(len, attempt)) > OVERFLOW_CHARS:
            return True
    return False


def _audit_test(attempts, p):
    replays = [_replay(attempt) for attempt in attempts]
    accepted = p is not None
    _, code, reply, executed = replays[-1] if accepted else ([], [], None, False)
    final = reply or ""
    return {
        "p": p,
        "unrun_final": accepted and not executed and bool(ACTION_INPUT.search(final)),
        "unseen_p": accepted and p != 1 and not _printed(p, [text for replay in replays for text in replay[0]]),
        "gave_up": p == 1 and bool(IMPOSSIBLE.search(final)),
        "no_model_output": accepted and not any(MODEL_COLUMN in block for block in code),
        "overflow": any(_overflowed(attempt) for attempt in attempts),
    }


def audit_trajectory(trajectory):
    tests = [_audit_test(*test) for test in _split_tests(trajectory["log"]["executor"])]
    accepted = [test for test in tests if test["p"] is not None]
    stats = [float(p) for p in trajectory["tracked_stat"]]
    if len(accepted) != len(stats) or not all(
        math.isclose(test["p"], p, rel_tol=1e-9) for test, p in zip(accepted, stats, strict=True)
    ):
        raise ValueError("the executor log does not match the tracked p-values")
    flags = {name: any(test[name] for test in tests) for name in FLAGS}
    flags["no_model_output"] = bool(accepted) and accepted[-1]["no_model_output"]
    return {
        "tests": tests,
        "flags": flags,
        "all_gave_up": bool(accepted) and all(test["gave_up"] for test in accepted),
    }


def verdict_depends_on_unseen(run, audit):
    accepted = [test for test in audit["tests"] if test["p"] is not None]
    if not any(test["unseen_p"] for test in accepted):
        return False
    evalue = math.prod(0.5 * test["p"] ** -0.5 for test in accepted if not test["unseen_p"])
    return (evalue > 1 / (run.get("alpha") or 0.1)) != bool(run.get("res"))


def _candidates(run, directory):
    name = f"{run['id']}.json"
    if directory is not None:
        yield Path(directory) / TRAJECTORIES / name
    recorded = run.get("trajectory_path")
    if recorded and Path(recorded).name == name:
        yield Path(recorded)


def load(run, directory=None):
    for path in _candidates(run, directory):
        try:
            if path.is_file():
                return audit_trajectory(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
    return None
