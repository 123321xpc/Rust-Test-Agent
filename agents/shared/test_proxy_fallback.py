"""Offline unit tests for 11322 proxy-first HTTP transport with sticky direct fallback."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

SHARED_DIR = Path(__file__).resolve().parent
AGENTS_DIR = SHARED_DIR.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


proxy_fallback = _load("test_shared_proxy_fallback", SHARED_DIR / "proxy_fallback.py")
agent_trace = _load("test_shared_agent_trace", SHARED_DIR / "agent_trace.py")


def _clear_proxy_env(monkeypatch):
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "FTP_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "ftp_proxy",
        "RUSTBENCH_FALLBACK_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_resolve_fallback_proxy_respects_primary_proxy(monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", "http://127.0.0.1:11322")
    assert proxy_fallback.resolve_fallback_proxy() == "http://127.0.0.1:11322"

    # Matching HTTP_PROXY/HTTPS_PROXY keeps fallback helper active so runtime disconnects still fall back to direct.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:11322")
    assert proxy_fallback.resolve_fallback_proxy() == "http://127.0.0.1:11322"

    # A different explicit primary proxy disables the fallback helper so the explicit proxy controls transport.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:11321")
    assert proxy_fallback.resolve_fallback_proxy() is None


def test_trace_http_client_uses_11322_proxy_first_against_local_proxy_server(tmp_path, monkeypatch):
    _clear_proxy_env(monkeypatch)
    seen_proxy_paths = []

    class ProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            seen_proxy_paths.append((self.path, payload["step"]))
            body = json.dumps({"choices": [{"message": {"content": f"ok-{payload['step']}"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    proxy_url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", proxy_url)
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    assert proxy_fallback.probe_http_proxy(proxy_url) is True

    trace_path = tmp_path / "proxy_first.jsonl"
    recorder = agent_trace.TraceRecorder(trace_path)
    direct_attempts = []

    def fail_direct(request):
        direct_attempts.append(str(request.url))
        raise AssertionError("direct transport should not be called when proxy succeeds")

    client = agent_trace.TraceHTTPClient(recorder, max_calls=5, transport_error_retries=0)
    client._transport = httpx.MockTransport(fail_direct)
    client._mounts = {}
    try:
        r1 = client.post("http://api.example.invalid/v1/chat/completions", json={"step": 1})
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "ok-1"

        r2 = client.post("http://api.example.invalid/v1/chat/completions", json={"step": 2})
        assert r2.status_code == 200
        assert r2.json()["choices"][0]["message"]["content"] == "ok-2"

        assert client.remaining_calls == 3
        assert direct_attempts == []
        assert seen_proxy_paths == [
            ("http://api.example.invalid/v1/chat/completions", 1),
            ("http://api.example.invalid/v1/chat/completions", 2),
        ]
    finally:
        client.close()
        server.shutdown()
        thread.join()
        server.server_close()

    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == [
        "api_request",
        "api_response",
        "api_request",
        "api_response",
    ]


def test_trace_http_client_sticky_direct_fallback_when_proxy_fails(tmp_path, monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", "http://127.0.0.1:11322")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:11322")

    trace_path = tmp_path / "trace_direct_fallback.jsonl"
    recorder = agent_trace.TraceRecorder(trace_path)
    proxy_attempts = []
    direct_attempts = []

    class BrokenProxyClient:
        def send(self, request, **kwargs):
            proxy_attempts.append(str(request.url))
            raise httpx.ConnectError("simulated proxy connection failure", request=request)

        def close(self):
            pass

    def ok_direct(request):
        payload = json.loads(request.content)
        direct_attempts.append((str(request.url), payload["step"]))
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"content": f"direct-{payload['step']}"}}]},
        )

    client = agent_trace.TraceHTTPClient(recorder, max_calls=5, transport_error_retries=0)
    client._proxy_fallback._proxy_client_factory = lambda **kw: BrokenProxyClient()
    client._transport = httpx.MockTransport(ok_direct)
    client._mounts = {}
    try:
        r1 = client.post("http://api.example.invalid/v1/chat/completions", json={"step": 1})
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "direct-1"

        r2 = client.post("http://api.example.invalid/v1/chat/completions", json={"step": 2})
        assert r2.status_code == 200
        assert r2.json()["choices"][0]["message"]["content"] == "direct-2"

        assert client.remaining_calls == 3
        assert len(proxy_attempts) == 1
        assert direct_attempts == [
            ("http://api.example.invalid/v1/chat/completions", 1),
            ("http://api.example.invalid/v1/chat/completions", 2),
        ]
    finally:
        client.close()

    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == [
        "api_request",
        "api_proxy_fallback",
        "api_response",
        "api_request",
        "api_response",
    ]


def test_trace_http_client_does_not_fallback_on_http_500_or_private_hosts(tmp_path, monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", "http://127.0.0.1:11322")

    recorder = agent_trace.TraceRecorder(tmp_path / "no_fallback.jsonl")
    proxy_calls = []

    class Fake500ProxyClient:
        def send(self, request, **kwargs):
            proxy_calls.append(str(request.url))
            return httpx.Response(500, request=request, json={"err": "500"})

        def close(self):
            pass

    client = agent_trace.TraceHTTPClient(recorder, server_error_retries=0)
    client._proxy_fallback._proxy_client_factory = lambda **kw: Fake500ProxyClient()
    client._transport = httpx.MockTransport(
        lambda req: (_ for _ in ()).throw(AssertionError("HTTP 500 must not fall back to direct"))
    )
    client._mounts = {}
    try:
        res = client.post("http://api.example.invalid/v1/chat/completions", json={})
        assert res.status_code == 500
    finally:
        client.close()
    assert proxy_calls == ["http://api.example.invalid/v1/chat/completions"]

    # Loopback and private LAN hosts (e.g. local Ollama) must bypass the proxy completely.
    proxy_clients_created = []

    def bad_factory(**kwargs):
        proxy_clients_created.append(kwargs)
        raise AssertionError("proxy should not be initialized for local/private hosts")

    client_priv = agent_trace.TraceHTTPClient(recorder, transport_error_retries=0)
    client_priv._proxy_fallback._proxy_client_factory = bad_factory
    client_priv._transport = httpx.MockTransport(
        lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused", request=req))
    )
    client_priv._mounts = {}
    try:
        for url in (
            "http://127.0.0.1:11434/v1/chat/completions",
            "http://192.168.126.81:11438/v1/chat/completions",
        ):
            with pytest.raises(httpx.ConnectError):
                client_priv.post(url, json={})
    finally:
        client_priv.close()
    assert proxy_clients_created == []


def test_limited_http_client_sticky_direct_fallback_preserves_call_budget(tmp_path, monkeypatch):
    import types

    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", "http://127.0.0.1:11322")

    rf_src = AGENTS_DIR / "rustforger" / "src"
    if str(rf_src) not in sys.path:
        sys.path.insert(0, str(rf_src))
    if importlib.util.find_spec("langchain_community") is None:
        lc_comm = types.ModuleType("langchain_community")
        lc_hist = types.ModuleType("langchain_community.chat_message_histories")
        lc_hist.ChatMessageHistory = object
        monkeypatch.setitem(sys.modules, "langchain_community", lc_comm)
        monkeypatch.setitem(sys.modules, "langchain_community.chat_message_histories", lc_hist)
    if importlib.util.find_spec("tiktoken") is None:
        monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(encoding_for_model=lambda *a, **k: None))
    agent_query_llm = _load("test_rf_agent_query_llm", rf_src / "agent_query_llm.py")
    repair_trace_mod = _load("test_rf_repair_trace", rf_src / "repair_trace.py")

    trace = repair_trace_mod.RepairTrace(tmp_path, "inst-1", "model-x")
    proxy_calls = []
    direct_calls = []

    class BrokenProxyClient:
        def send(self, request, **kwargs):
            proxy_calls.append(json.loads(request.content)["turn"])
            raise httpx.ConnectTimeout("timeout", request=request)

        def close(self):
            pass

    client = agent_query_llm.LimitedHTTPClient(limit=5, trace=trace)
    client._proxy_fallback._proxy_client_factory = lambda **kw: BrokenProxyClient()
    client._transport = httpx.MockTransport(
        lambda req: (
            direct_calls.append(json.loads(req.content)["turn"])
            or httpx.Response(200, request=req, json={"usage": {"prompt_tokens": 2, "completion_tokens": 3}})
        )
    )
    client._mounts = {}
    try:
        r1 = client.post("http://api.example.invalid/v1/chat/completions", json={"turn": 1})
        r2 = client.post("http://api.example.invalid/v1/chat/completions", json={"turn": 2})
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert client.calls == 2
        assert proxy_calls == [1]
        assert direct_calls == [1, 2]
    finally:
        client.close()

    events = [json.loads(line)["event"] for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert "api_proxy_fallback" in events


def test_resolve_llm_timeout_relaxes_local_and_private_endpoints(monkeypatch):
    monkeypatch.delenv("BASE_URL", raising=False)
    assert proxy_fallback.resolve_llm_timeout() == 180.0
    assert proxy_fallback.resolve_llm_timeout("https://api.openai.com/v1") == 180.0
    assert proxy_fallback.resolve_llm_timeout("https://dashscope.aliyuncs.com/compatible-mode/v1") == 180.0

    for url in (
        "http://127.0.0.1:11437/v1",
        "http://localhost:11434/v1",
        "http://[::1]:11437/v1",
        "http://192.168.126.81:11438/v1",
        "http://10.0.0.5:8000/v1",
        "http://gpu120:11438/v1",
        "http://host.docker.internal:11437/v1",
    ):
        assert proxy_fallback.resolve_llm_timeout(url) == 600.0

    monkeypatch.setenv("BASE_URL", "http://127.0.0.1:11437/v1")
    assert proxy_fallback.resolve_llm_timeout() == 600.0


def test_trace_http_client_lifts_default_timeout_only_for_private_requests(tmp_path, monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.delenv("BASE_URL", raising=False)
    recorder = agent_trace.TraceRecorder(tmp_path / "timeout_trace.jsonl")
    seen_timeouts = []

    def inspect_transport(request):
        seen_timeouts.append((str(request.url), dict(request.extensions.get("timeout", {}))))
        return httpx.Response(200, request=request, json={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    client_priv = agent_trace.TraceHTTPClient(recorder, base_url="http://127.0.0.1:11437/v1")
    assert client_priv.timeout.read == 600.0
    client_priv.close()

    client = agent_trace.TraceHTTPClient(recorder)
    assert client.timeout.read == 180.0
    client._transport = httpx.MockTransport(inspect_transport)
    client._mounts = {}
    try:
        client.post("http://127.0.0.1:11437/v1/chat/completions", json={}, timeout=180.0)
        client.post("http://192.168.126.81:11438/v1/chat/completions", json={}, timeout=180.0)
        client.post("https://api.example.invalid/v1/chat/completions", json={}, timeout=180.0)
        client.post("http://127.0.0.1:11437/v1/chat/completions", json={}, timeout=2.0)
    finally:
        client.close()

    assert seen_timeouts[0][1]["read"] == 600.0
    assert seen_timeouts[0][1]["write"] == 600.0
    assert seen_timeouts[0][1]["pool"] == 600.0
    assert seen_timeouts[1][1]["read"] == 600.0
    assert seen_timeouts[2][1]["read"] == 180.0
    assert seen_timeouts[3][1]["read"] == 2.0

