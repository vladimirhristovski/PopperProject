import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from popper.llm.utils import parse_llm_output

import popper_upgrade.serving.usage as usage_module
from popper_upgrade.serving.usage import UsageCounter, UsageProxy, proxy_timeout_s
from popper_upgrade.tests.fakes import FakeUpstream, post_chat


@pytest.fixture
def make_proxy():
    started = []

    def make(body):
        upstream = FakeUpstream(body)
        counter = UsageCounter()
        proxy = UsageProxy(0, upstream.port, counter, upstream_host="127.0.0.1")
        proxy.start()
        started.append((upstream, proxy))
        return upstream, proxy, counter

    yield make
    for upstream, proxy in started:
        proxy.stop()
        upstream.close()


def test_counter_is_none_until_first_usage():
    counter = UsageCounter()

    assert counter.snapshot() == (None, None)
    counter.add(None)
    counter.add({})
    assert counter.snapshot() == (None, None)
    counter.add({"prompt_tokens": 3, "completion_tokens": 2})
    counter.add({"prompt_tokens": 4})
    assert counter.snapshot() == (7, 2)
    counter.reset()
    assert counter.snapshot() == (None, None)


def test_counter_is_thread_safe():
    counter = UsageCounter()

    def work():
        for _ in range(500):
            counter.add({"prompt_tokens": 1, "completion_tokens": 2})

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert counter.snapshot() == (4000, 8000)


def test_usage_proxy_is_transparent(make_proxy):
    tool_call = {"function": {"arguments": '{"a": 1}'}}
    calls = json.dumps({"tool_calls": [tool_call]})
    usage = json.dumps({"prompt_tokens": 5, "completion_tokens": 6})
    body = f'{{"choices": [{{"message": {calls}}}],   "usage":\t{usage}}}\n'.encode()
    upstream, proxy, counter = make_proxy(body)
    request = {"messages": [], "tools": [{"type": "function"}], "tool_choice": "auto"}

    returned = post_chat(proxy.port, request)

    assert returned == body
    assert upstream.requests == [("/v1/chat/completions", json.dumps(request).encode())]
    assert counter.snapshot() == (5, 6)


def test_usage_proxy_reports_upstream_failure_as_502():
    counter = UsageCounter()
    proxy = UsageProxy(0, 1, counter, upstream_host="127.0.0.1")
    proxy.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as info:
            post_chat(proxy.port, {})
    finally:
        proxy.stop()

    assert info.value.code == 502
    assert counter.snapshot() == (None, None)


PRICING = {"input": 2, "output": 10}
PAID_REQUEST = {"messages": [{"role": "user", "content": "x" * 300}], "max_tokens": 1000}
WORST_CASE_LOW = 1000 * 10 / 1e6


class ScriptedUpstream:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                outer.requests.append(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                outer.calls += 1
                status, body, *kind = outer.responses.pop(0)
                if status is None:
                    self.connection.close()
                    return
                self.send_response(status)
                self.send_header("Content-Type", kind[0] if kind else "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def paid_proxy():
    started = []

    def make(responses, pricing=PRICING, upstream_port=None):
        upstream = ScriptedUpstream(responses)
        counter = UsageCounter(pricing)
        proxy = UsageProxy(0, upstream_port or upstream.port, counter, upstream_host="127.0.0.1")
        proxy.start()
        started.append((upstream, proxy))
        return upstream, proxy, counter

    yield make
    for upstream, proxy in started:
        proxy.stop()
        upstream.close()


def _usage_body(prompt=10, completion=5):
    return json.dumps({"usage": {"prompt_tokens": prompt, "completion_tokens": completion}}).encode()


@pytest.mark.parametrize(("failure", "status"), [((500, b'{"error": "boom"}'), 500), ((None, b""), 502)])
def test_upstream_failure_is_charged_at_the_worst_case_and_logged(paid_proxy, capsys, failure, status):
    _, proxy, counter = paid_proxy([failure])

    with pytest.raises(urllib.error.HTTPError) as caught:
        post_chat(proxy.port, PAID_REQUEST)

    assert caught.value.code == status
    assert WORST_CASE_LOW < counter.cost_usd() < WORST_CASE_LOW * 1.05
    assert counter.total_cost_usd() == counter.cost_usd()
    assert counter.snapshot() == (None, None)
    assert "worst-case" in capsys.readouterr().out


def test_unreachable_upstream_is_not_charged(paid_proxy):
    _, proxy, counter = paid_proxy([], upstream_port=1)

    with pytest.raises(urllib.error.HTTPError):
        post_chat(proxy.port, PAID_REQUEST)

    assert counter.total_cost_usd() == 0.0


def test_response_without_usage_is_charged_at_the_worst_case(paid_proxy, capsys):
    _, proxy, counter = paid_proxy([(200, b'{"choices": []}')])

    post_chat(proxy.port, PAID_REQUEST)

    assert WORST_CASE_LOW < counter.cost_usd() < WORST_CASE_LOW * 1.05
    assert "no usage" in capsys.readouterr().out


def test_response_with_usage_is_charged_exactly(paid_proxy):
    _, proxy, counter = paid_proxy([(200, _usage_body(10, 5))])

    post_chat(proxy.port, PAID_REQUEST)

    assert counter.cost_usd() == pytest.approx((10 * 2 + 5 * 10) / 1e6)


def test_the_worst_case_uses_the_default_cap_when_the_request_names_none(paid_proxy):
    _, proxy, counter = paid_proxy([(200, b"{}")])

    post_chat(proxy.port, {"messages": [{"role": "user", "content": "hi"}]})

    assert counter.cost_usd() == pytest.approx(WORST_CASE_DEFAULT, rel=0.01)


WORST_CASE_DEFAULT = 8192 * 10 / 1e6


def test_unpriced_serving_is_never_charged(paid_proxy):
    _, proxy, counter = paid_proxy([(500, b"{}"), (200, b"{}")], pricing=None)

    with pytest.raises(urllib.error.HTTPError):
        post_chat(proxy.port, PAID_REQUEST)
    post_chat(proxy.port, PAID_REQUEST)

    assert counter.cost_usd() is None
    assert counter.total_cost_usd() == 0.0


def _sse(*chunks):
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks).encode() + b"data: [DONE]\n\n"


STREAM_CHUNKS = [
    {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
    {"choices": [{"delta": {}, "finish_reason": "length"}]},
    {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
]


def test_streaming_is_metered_for_paid_models_and_relayed_unchanged(paid_proxy):
    body = _sse(*STREAM_CHUNKS)
    upstream, proxy, counter = paid_proxy([(200, body, "text/event-stream")])

    returned = post_chat(proxy.port, {**PAID_REQUEST, "stream": True})

    assert returned == body
    assert upstream.calls == 1
    assert json.loads(upstream.requests[0])["stream_options"] == {"include_usage": True}
    assert counter.snapshot() == (10, 5)
    assert counter.cost_usd() == pytest.approx((10 * 2 + 5 * 10) / 1e6)
    assert counter.finish_snapshot() == {"length": 1}


def test_stream_usage_option_keeps_other_options_and_skips_plain_requests(paid_proxy):
    upstream, proxy, _ = paid_proxy([(200, b"{}"), (200, b"{}")], pricing=None)

    post_chat(proxy.port, {"messages": [], "stream": True, "stream_options": {"continuous_usage_stats": True}})
    post_chat(proxy.port, {"messages": [], "stream": False})

    assert json.loads(upstream.requests[0])["stream_options"] == {"continuous_usage_stats": True, "include_usage": True}
    assert "stream_options" not in json.loads(upstream.requests[1])


def test_stream_without_usage_is_charged_at_the_worst_case(paid_proxy, capsys):
    chunks = STREAM_CHUNKS[:2]
    _, proxy, counter = paid_proxy([(200, _sse(*chunks), "text/event-stream")])

    post_chat(proxy.port, {**PAID_REQUEST, "stream": True})

    assert WORST_CASE_LOW < counter.cost_usd() < WORST_CASE_LOW * 1.05
    assert "no usage" in capsys.readouterr().out


def test_streaming_passes_through_for_free_models(paid_proxy):
    _, proxy, counter = paid_proxy([(200, _sse(*STREAM_CHUNKS), "text/event-stream")], pricing=None)

    post_chat(proxy.port, {**PAID_REQUEST, "stream": True})

    assert counter.snapshot() == (10, 5)
    assert counter.cost_usd() is None


def test_finish_reasons_are_counted_per_call_and_reset(paid_proxy):
    def reply(reason):
        return (200, json.dumps({"choices": [{"finish_reason": reason, "message": {"content": "x"}}]}).encode())

    _, proxy, counter = paid_proxy([reply("stop"), reply("length"), reply("length"), (200, b"{}")], pricing=None)

    for _ in range(4):
        post_chat(proxy.port, {"messages": []})

    assert counter.finish_snapshot() == {"stop": 1, "length": 2}
    assert counter.truncated_calls() == 2
    counter.reset()
    assert counter.finish_snapshot() == {}
    assert counter.truncated_calls() == 0


def test_non_stream_responses_get_latex_escapes_repaired(paid_proxy):
    broken = r'{"type": "tool_calls", "content": [{"name": "f", "arguments": {"t": "p \approx 0 \theta \ge"}}]}'
    arguments = r'{"x": "\ge"}'
    reply = json.dumps(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "scratch\n" + broken,
                        "tool_calls": [{"function": {"name": "f", "arguments": arguments}}],
                    },
                }
            ]
        }
    ).encode()
    _, proxy, _ = paid_proxy([(200, reply)], pricing=None)

    message = json.loads(post_chat(proxy.port, {"messages": []}))["choices"][0]["message"]

    _, parsed = parse_llm_output(message["content"])
    assert parsed["content"][0]["arguments"]["t"] == r"p \approx 0 \theta \ge"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"x": r"\ge"}


def test_calls_past_the_spend_limit_get_a_429_without_reaching_upstream(paid_proxy):
    upstream, proxy, counter = paid_proxy([(200, _usage_body(0, 10000)), (200, _usage_body())])
    counter.set_limit(0.05)

    post_chat(proxy.port, PAID_REQUEST)
    with pytest.raises(urllib.error.HTTPError) as caught:
        post_chat(proxy.port, PAID_REQUEST)

    body = json.loads(caught.value.read())
    assert caught.value.code == 429
    assert body["error"]["type"] == "budget_exceeded"
    assert "spend limit" in body["error"]["message"]
    assert upstream.calls == 1
    assert counter.total_cost_usd() == pytest.approx(0.1)


def test_calls_below_the_spend_limit_go_through(paid_proxy):
    upstream, proxy, counter = paid_proxy([(200, _usage_body()), (200, _usage_body())])
    counter.set_limit(0.05)

    post_chat(proxy.port, PAID_REQUEST)
    post_chat(proxy.port, PAID_REQUEST)

    assert upstream.calls == 2


def test_proxy_timeout_defaults_to_1800_and_reads_the_environment():
    assert proxy_timeout_s({}) == 1800
    assert proxy_timeout_s({"POPPER_PROXY_TIMEOUT_S": "42"}) == 42
    assert proxy_timeout_s({"POPPER_PROXY_TIMEOUT_S": "bad"}) == 1800
    assert proxy_timeout_s({"POPPER_PROXY_TIMEOUT_S": "0"}) == 1800


def test_relay_upstream_timeout_comes_from_the_constant(make_proxy, monkeypatch):
    upstream, proxy, _ = make_proxy(b"{}")
    seen = []
    real = urllib.request.urlopen

    def spy(request, *args, **kwargs):
        if f":{upstream.port}/" in getattr(request, "full_url", ""):
            seen.append(kwargs.get("timeout"))
        return real(request, *args, **kwargs)

    monkeypatch.setattr(usage_module, "PROXY_TIMEOUT_S", 321.0)
    monkeypatch.setattr(urllib.request, "urlopen", spy)

    post_chat(proxy.port, {"messages": []})

    assert seen == [321.0]


def test_upstream_http_errors_are_relayed_with_their_status_and_body(paid_proxy):
    body = b'{"error": {"message": "maximum context length is 65536 tokens", "code": 400}}'
    _, proxy, _ = paid_proxy([(400, body, "application/json; charset=utf-8")])

    with pytest.raises(urllib.error.HTTPError) as caught:
        post_chat(proxy.port, PAID_REQUEST)

    assert caught.value.code == 400
    assert caught.value.read() == body
    assert caught.value.headers["Content-Type"] == "application/json; charset=utf-8"


def test_upstream_http_error_without_a_body_is_relayed_empty(paid_proxy):
    _, proxy, _ = paid_proxy([(404, b"")])

    with pytest.raises(urllib.error.HTTPError) as caught:
        post_chat(proxy.port, PAID_REQUEST)

    assert caught.value.code == 404
    assert caught.value.read() == b""
