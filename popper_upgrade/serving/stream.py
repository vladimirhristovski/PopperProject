import json

EVENT_STREAM = "text/event-stream"
DATA_PREFIX = "data:"
DONE = "[DONE]"


def is_event_stream(content_type):
    return EVENT_STREAM in (content_type or "").lower()


def with_stream_usage(body):
    try:
        data = json.loads(body)
    except (TypeError, ValueError):
        return body
    if not isinstance(data, dict) or data.get("stream") is not True:
        return body
    options = data.get("stream_options")
    if isinstance(options, dict) and options.get("include_usage") is True:
        return body
    data["stream_options"] = {**(options if isinstance(options, dict) else {}), "include_usage": True}
    return json.dumps(data).encode()


def _chunks(body):
    text = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else str(body)
    for line in text.splitlines():
        if not line.startswith(DATA_PREFIX):
            continue
        payload = line[len(DATA_PREFIX) :].strip()
        if not payload or payload == DONE:
            continue
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue
        if isinstance(chunk, dict):
            yield chunk


def finish_reason_of(data):
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list):
        return None
    for choice in choices:
        reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        if reason:
            return reason
    return None


def read_stream(body):
    usage = None
    finish = None
    for chunk in _chunks(body):
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        reason = finish_reason_of(chunk)
        if reason:
            finish = reason
    return usage, finish
