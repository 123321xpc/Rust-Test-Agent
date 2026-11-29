"""Offline tests for model API and repair trajectory recording."""

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from agent_trace import APIServerError, TraceHTTPClient, TraceRecorder


def entries(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_callbacks_record_model_and_tool_trajectory_and_redact(tmp_path):
    path = tmp_path / 'nested' / 'run.jsonl'
    recorder = TraceRecorder(path, secrets=['secret-key'])
    model_run, tool_run = uuid.uuid4(), uuid.uuid4()
    recorder.on_chat_model_start({}, [[HumanMessage(content='fix code')]], run_id=model_run,
                                 invocation_params={'model': 'example', 'api_key': 'secret-key'})
    recorder.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage(content='inspect file'))]]),
                        run_id=model_run)
    recorder.on_tool_start({'name': 'read_file'}, 'src/lib.rs', run_id=tool_run,
                           parent_run_id=model_run, inputs={'path': 'src/lib.rs'})
    recorder.on_tool_end('file contains secret-key', run_id=tool_run)
    recorder.on_tool_error(ValueError('secret-key error'), run_id=tool_run)
    recorder.on_llm_error(RuntimeError('request failed'), run_id=model_run)

    events = entries(path)
    assert [event['event'] for event in events] == [
        'model_start', 'model_end', 'tool_start', 'tool_end', 'tool_error', 'model_error'
    ]
    assert events[0]['messages'][0][0]['content'] == 'fix code'
    assert events[0]['invocation_params']['api_key'] == '[REDACTED]'
    assert events[2]['input']['path'] == 'src/lib.rs'
    assert events[2]['parent_run_id'] == str(model_run)
    assert events[3]['output'] == 'file contains [REDACTED]'
    assert 'secret-key' not in path.read_text(encoding='utf-8')


def test_5xx_retries_every_5s_and_recovers(tmp_path, monkeypatch):
    path = tmp_path / 'retry_5xx.jsonl'
    recorder = TraceRecorder(path)
    client = TraceHTTPClient(recorder, max_calls=2)
    sleeps = []
    monkeypatch.setattr('time.sleep', sleeps.append)
    responses = iter([
        httpx.Response(520, json={'error': 'unknown'}),
        httpx.Response(522, json={'error': 'timeout'}),
        httpx.Response(525, json={'error': 'ssl'}),
        httpx.Response(502, json={'error': 'bad gateway'}),
        httpx.Response(503, json={'error': 'unavailable'}),
        httpx.Response(200, json={'choices': [{'message': {'content': 'recovered'}}]}),
    ])
    client._transport = httpx.MockTransport(lambda request: next(responses))
    client._mounts = {}
    try:
        res = client.post('https://example.test/v1/chat/completions', json={'messages': []})
        assert res.status_code == 200
        assert res.json()['choices'][0]['message']['content'] == 'recovered'
        assert client.remaining_calls == 1
    finally:
        client.close()
    assert sleeps == [5.0, 5.0, 5.0, 5.0, 5.0]
    events = entries(path)
    assert [e['event'] for e in events].count('api_request') == 6
    assert [e['status'] for e in events if e['event'] == 'api_retry'] == [520, 522, 525, 502, 503]


def test_transient_401_auth_unavailable_retries_and_recovers(tmp_path, monkeypatch):
    path = tmp_path / 'retry_401.jsonl'
    recorder = TraceRecorder(path)
    client = TraceHTTPClient(recorder, max_calls=2)
    sleeps = []
    monkeypatch.setattr('time.sleep', sleeps.append)
    responses = iter([
        httpx.Response(401, json={'error': {'message': 'Encountered invalidated oauth token for user, failing request', 'code': 'auth_unavailable'}}),
        httpx.Response(401, json={'error': {'message': 'Encountered invalidated oauth token for user, failing request', 'code': 'auth_unavailable'}}),
        httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}}]}),
    ])
    client._transport = httpx.MockTransport(lambda request: next(responses))
    client._mounts = {}
    try:
        res = client.post('https://example.test/v1/chat/completions', json={'messages': []})
        assert res.status_code == 200
        assert client.remaining_calls == 1
        assert client.stage_calls_made == 1
    finally:
        client.close()
    assert sleeps == [5.0, 5.0]
    events = entries(path)
    assert [e['status'] for e in events if e['event'] == 'api_retry'] == [401, 401]


def test_401_non_transient_and_exhausted_bound(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr('time.sleep', sleeps.append)

    # Ordinary 401 does not retry
    c1 = TraceHTTPClient(TraceRecorder(tmp_path / 'bad_key.jsonl'))
    c1._transport = httpx.MockTransport(lambda request: httpx.Response(401, json={'error': {'message': 'invalid api key'}}))
    c1._mounts = {}
    try:
        assert c1.post('https://example.test/v1/chat/completions', json={'messages': []}).status_code == 401
    finally:
        c1.close()
    assert sleeps == []

    # Transient auth_unavailable stops after auth_error_retries=3
    c2 = TraceHTTPClient(TraceRecorder(tmp_path / 'auth_exhausted.jsonl'), auth_error_retries=3)
    c2._transport = httpx.MockTransport(
        lambda request: httpx.Response(401, json={'error': {'code': 'auth_unavailable', 'message': 'invalidated oauth token'}})
    )
    c2._mounts = {}
    try:
        assert c2.post('https://example.test/v1/chat/completions', json={'messages': []}).status_code == 401
    finally:
        c2.close()
    assert sleeps == [5.0, 5.0, 5.0]


def test_transient_401_408_409_429_and_transport_retry_every_5s_without_abort(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr('time.sleep', sleeps.append)

    # Default auth_error_retries=None retries >3 consecutive 401 auth_unavailable errors until recovery
    c_auth = TraceHTTPClient(TraceRecorder(tmp_path / 'auth_inf.jsonl'), max_calls=2)
    auth_responses = iter([
        httpx.Response(401, json={'error': {'code': 'auth_unavailable', 'message': 'invalidated oauth token'}}),
        httpx.Response(401, json={'error': {'code': 'auth_unavailable', 'message': 'invalidated oauth token'}}),
        httpx.Response(401, json={'error': {'code': 'auth_unavailable', 'message': 'invalidated oauth token'}}),
        httpx.Response(401, json={'error': {'code': 'auth_unavailable', 'message': 'invalidated oauth token'}}),
        httpx.Response(200, json={'choices': [{'message': {'content': 'auth recovered'}}]}),
    ])
    c_auth._transport = httpx.MockTransport(lambda request: next(auth_responses))
    c_auth._mounts = {}
    try:
        res = c_auth.post('https://example.test/v1/chat/completions', json={'messages': []})
        assert res.status_code == 200
        assert c_auth.remaining_calls == 1
    finally:
        c_auth.close()
    assert sleeps == [5.0, 5.0, 5.0, 5.0]

    # 408 / 409 / 429 and httpx.TransportError retry every 5s when transport_error_retries=None
    sleeps.clear()
    rec = TraceRecorder(tmp_path / 'all_transient.jsonl')
    c_all = TraceHTTPClient(rec, max_calls=2, transport_error_retries=None)
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(408, request=request, json={'error': 'timeout'})
        if calls == 2:
            return httpx.Response(409, request=request, json={'error': 'conflict'})
        if calls == 3:
            return httpx.Response(429, request=request, json={'error': 'rate limit'})
        if calls == 4:
            raise httpx.ReadTimeout('timed out', request=request)
        if calls == 5:
            raise httpx.RemoteProtocolError('peer closed connection', request=request)
        return httpx.Response(200, request=request, json={'choices': [{'message': {'content': 'ok'}}]})

    c_all._transport = httpx.MockTransport(handler)
    c_all._mounts = {}
    try:
        res = c_all.post('https://example.test/v1/chat/completions', json={'messages': []})
        assert res.status_code == 200
        assert res.json()['choices'][0]['message']['content'] == 'ok'
        assert c_all.remaining_calls == 1
    finally:
        c_all.close()
    assert sleeps == [5.0, 5.0, 5.0, 5.0, 5.0]
    events = entries(tmp_path / 'all_transient.jsonl')
    assert [e['event'] for e in events].count('api_retry') == 5
