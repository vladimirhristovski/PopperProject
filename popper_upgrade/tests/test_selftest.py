import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cluster import selftest
from popper_upgrade.models import ServingError
from popper_upgrade.serving.fake import FakeVllmServer

GOOD = b'{"choices": [{"message": {"content": "OK"}}]}'


class Stub:
    def __init__(self, respond=None, barrier=True):
        self.requests = []
        self.in_flight = 0
        self.peak = 0
        self.lock = threading.Lock()
        self.gate = threading.Barrier(2, timeout=5) if barrier else None
        self.respond = respond or (lambda index: (200, GOOD))
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                with stub.lock:
                    index = len(stub.requests)
                    stub.requests.append((self.path, body))
                    stub.in_flight += 1
                    stub.peak = max(stub.peak, stub.in_flight)
                try:
                    if stub.gate is not None:
                        stub.gate.wait()
                    status, payload = stub.respond(index)
                finally:
                    with stub.lock:
                        stub.in_flight -= 1
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    made = []

    def make(**kwargs):
        made.append(Stub(**kwargs))
        return made[-1]

    yield make
    for item in made:
        item.close()


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_constants_and_error_type():
    assert selftest.PROBE_DEADLINE_S == 180
    assert issubclass(selftest.SelfTestFailed, ServingError)


def test_parallel_probe_passes_with_two_concurrent_requests_in_flight(stub):
    upstream = stub()

    selftest.parallel_probe(upstream.port, "org/model")

    assert upstream.peak == 2
    assert len(upstream.requests) == 2
    path, body = upstream.requests[0]
    assert path == "/v1/chat/completions"
    assert b'"model": "org/model"' in body
    assert b"Reply with OK." in body
    assert b'"max_tokens": 8' in body


def test_probe_names_the_failed_request_and_its_http_status(stub):
    upstream = stub(respond=lambda index: (503, b"{}") if index % 2 == 1 else (200, GOOD))

    with pytest.raises(selftest.SelfTestFailed) as caught:
        selftest.parallel_probe(upstream.port, "m", sleep=lambda seconds: None)

    message = str(caught.value)
    assert f"port {upstream.port}" in message
    assert "parallel probe" in message
    assert "HTTP 503" in message
    assert message.count("request ") == 1


def test_probe_rejects_empty_choices(stub):
    upstream = stub(respond=lambda index: (200, b'{"choices": []}'))

    with pytest.raises(selftest.SelfTestFailed) as caught:
        selftest.parallel_probe(upstream.port, "m", sleep=lambda seconds: None)

    message = str(caught.value)
    assert "request 0" in message and "request 1" in message
    assert "choices" in message


def test_probe_reports_a_connection_error():
    port = _free_port()

    with pytest.raises(selftest.SelfTestFailed) as caught:
        selftest.parallel_probe(port, "m", deadline_s=5, sleep=lambda seconds: None)

    assert f"port {port}" in str(caught.value)


def test_probe_deadline_names_the_slow_request():
    release = threading.Event()

    def post(port, payload, timeout):
        if threading.current_thread().name == "selftest-1":
            release.wait(10)
        return {"choices": [{"message": {"content": "OK"}}]}

    started = time.monotonic()
    with pytest.raises(selftest.SelfTestFailed) as caught:
        selftest.parallel_probe(4321, "m", deadline_s=0.3, post=post, sleep=lambda seconds: None)
    release.set()

    message = str(caught.value)
    assert time.monotonic() - started < 3
    assert "port 4321" in message
    assert "request 1" in message and "request 0" not in message
    assert "no answer" in message
    assert " s" in message


def test_a_failing_probe_is_retried_once_after_the_delay_and_passes(stub):
    sleeps = []
    attempts = []

    def post(port, payload, timeout):
        attempts.append(1)
        if len(attempts) <= 2:
            raise ConnectionError("not ready yet")
        return {"choices": [{"message": {"content": "OK"}}]}

    selftest.parallel_probe(4321, "m", post=post, sleep=sleeps.append)

    assert sleeps == [30]
    assert len(attempts) == 4


def test_a_probe_that_fails_twice_raises_after_exactly_one_retry():
    sleeps = []
    attempts = []

    def post(port, payload, timeout):
        attempts.append(1)
        raise ConnectionError("still down")

    with pytest.raises(selftest.SelfTestFailed) as caught:
        selftest.parallel_probe(4321, "m", post=post, sleep=sleeps.append)

    assert sleeps == [30]
    assert len(attempts) == 4
    assert "port 4321" in str(caught.value) and "still down" in str(caught.value)


def test_a_passing_probe_never_sleeps():
    sleeps = []

    selftest.parallel_probe(
        4321, "m", post=lambda port, payload, timeout: {"choices": [{}]}, sleep=sleeps.append
    )

    assert sleeps == []


def test_retry_delay_constant():
    assert selftest.RETRY_DELAY_S == 30


def test_probe_works_against_the_fake_backend():
    port = _free_port()
    server = FakeVllmServer("fake", port, host="127.0.0.1")
    server.start()
    try:
        selftest.parallel_probe(port, "fake")
    finally:
        server.stop()
