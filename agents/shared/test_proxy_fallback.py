"""Offline unit tests for direct-first HTTP transport with sticky 11322 proxy fallback."""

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

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:11321")
    assert proxy_fallback.resolve_fallback_proxy() is None


def test_trace_http_client_sticky_fallback_against_local_proxy_server(tmp_path, monkeypatch):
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
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", f"http://127.0.0.1:{server.server_port}")

    trace_path = tmp_path / "trace.jsonl"
    recorder = agent_trace.TraceRecorder(trace_path)
    direct_attempts = []

    def fail_direct(request):
        direct_attempts.append(str(request.url))
        raise httpx.ConnectError("simulated direct network failure", request=request)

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
        assert len(direct_attempts) == 1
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
        "api_proxy_fallback",
        "api_response",
        "api_request",
        "api_response",
    ]


def test_trace_http_client_does_not_fallback_on_http_500_or_loopback(tmp_path, monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", "http://127.0.0.1:11322")

    recorder = agent_trace.TraceRecorder(tmp_path / "no_fallback.jsonl")
    proxy_clients_created = []

    def bad_factory(**kwargs):
        proxy_clients_created.append(kwargs)
        raise AssertionError("fallback proxy should not be initialized")

    client = agent_trace.TraceHTTPClient(recorder, server_error_retries=0)
    client._proxy_fallback._proxy_client_factory = bad_factory
    client._transport = httpx.MockTransport(lambda req: httpx.Response(500, request=req, json={"err": "500"}))
    client._mounts = {}
    try:
        res = client.post("http://api.example.invalid/v1/chat/completions", json={})
        assert res.status_code == 500
    finally:
        client.close()
    assert proxy_clients_created == []

    # Loopback hosts (e.g. local Ollama) must stay direct even on ConnectError.
    client_lb = agent_trace.TraceHTTPClient(recorder, transport_error_retries=0)
    client_lb._proxy_fallback._proxy_client_factory = bad_factory
    client_lb._transport = httpx.MockTransport(
        lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused", request=req))
    )
    client_lb._mounts = {}
    try:
        with pytest.raises(httpx.ConnectError):
            client_lb.post("http://127.0.0.1:11434/v1/chat/completions", json={})
    finally:
        client_lb.close()
    assert proxy_clients_created == []


def test_limited_http_client_sticky_fallback_preserves_call_budget(tmp_path, monkeypatch):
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
    direct_calls = []
    proxy_calls = []

    class FakeProxyClient:
        def send(self, request, **kwargs):
            proxy_calls.append(json.loads(request.content)["turn"])
            return httpx.Response(200, request=request, json={"usage": {"prompt_tokens": 2, "completion_tokens": 3}})

        def close(self):
            pass

    client = agent_query_llm.LimitedHTTPClient(limit=5, trace=trace)
    client._proxy_fallback._proxy_client_factory = lambda **kw: FakeProxyClient()
    client._transport = httpx.MockTransport(
        lambda req: (
            direct_calls.append(req.url.path)
            or (_ for _ in ()).throw(httpx.ConnectTimeout("timeout", request=req))
        )
    )
    client._mounts = {}
    try:
        r1 = client.post("http://api.example.invalid/v1/chat/completions", json={"turn": 1})
        r2 = client.post("http://api.example.invalid/v1/chat/completions", json={"turn": 2})
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert client.calls == 2
        assert len(direct_calls) == 1
        assert proxy_calls == [1, 2]
    finally:
        client.close()

    events = [json.loads(line)["event"] for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert "api_proxy_fallback" in events
