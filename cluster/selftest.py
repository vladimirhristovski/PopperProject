import json
import threading
import time
import urllib.error
import urllib.request

from popper_upgrade.models import ServingError

PROBE_DEADLINE_S = 180
PROBE_HOST = "127.0.0.1"
PROBE_REQUESTS = 2
PROBE_PROMPT = "Reply with OK."
PROBE_MAX_TOKENS = 8
RETRY_DELAY_S = 30


class SelfTestFailed(ServingError):
    pass


def _post(port, payload, timeout):
    request = urllib.request.Request(
        f"http://{PROBE_HOST}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _describe(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    return f"{type(exc).__name__}: {exc}"


def _problem(box):
    if "error" in box:
        return _describe(box["error"])
    if "value" not in box:
        return "no answer"
    value = box["value"]
    if not isinstance(value, dict) or not value.get("choices"):
        return "answered without choices"
    return None


def _probe_once(port, model_id, deadline_s, post):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROBE_PROMPT}],
        "max_tokens": PROBE_MAX_TOKENS,
    }
    boxes = [{} for _ in range(PROBE_REQUESTS)]

    def send(box):
        try:
            box["value"] = post(port, payload, deadline_s)
        except BaseException as exc:
            box["error"] = exc

    started = time.monotonic()
    threads = [
        threading.Thread(target=send, args=(box,), name=f"selftest-{index}", daemon=True)
        for index, box in enumerate(boxes)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0.0, deadline_s - (time.monotonic() - started)))
    elapsed = time.monotonic() - started
    failures = [
        f"request {index} {problem}"
        for index, box in enumerate(boxes)
        if (problem := _problem(box)) is not None
    ]
    if failures:
        raise SelfTestFailed(
            f"parallel probe failed on port {port}: " + "; ".join(failures) + f" (after {elapsed:.1f} s)"
        )


def parallel_probe(port, model_id, deadline_s=PROBE_DEADLINE_S, post=_post, sleep=time.sleep):
    try:
        _probe_once(port, model_id, deadline_s, post)
    except SelfTestFailed:
        sleep(RETRY_DELAY_S)
        _probe_once(port, model_id, deadline_s, post)
