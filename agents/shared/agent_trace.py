"""Append model requests, responses, and agent tool events to a run trace."""

import importlib.util
import json
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from langchain_core.callbacks import BaseCallbackHandler


def _load_proxy_fallback():
    if "shared_proxy_fallback" in sys.modules:
        return sys.modules["shared_proxy_fallback"]
    shared_dir = Path(__file__).resolve().parents[1] / "shared"
    path = shared_dir / "proxy_fallback.py"
    spec = importlib.util.spec_from_file_location("shared_proxy_fallback", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared proxy fallback: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["shared_proxy_fallback"] = mod
    spec.loader.exec_module(mod)
    return mod


_PROXY_FALLBACK = _load_proxy_fallback()
ProxyFallbackHelper = _PROXY_FALLBACK.ProxyFallbackHelper
resolve_fallback_proxy = _PROXY_FALLBACK.resolve_fallback_proxy
resolve_llm_timeout = _PROXY_FALLBACK.resolve_llm_timeout


def _extract_cached_tokens(usage):
    """Extract provider-reported cached prompt token count when present."""
    if not isinstance(usage, dict):
        return None
    prompt_details = usage.get('prompt_tokens_details')
    input_details = usage.get('input_tokens_details')
    candidates = (
        prompt_details.get('cached_tokens') if isinstance(prompt_details, dict) else None,
        input_details.get('cached_tokens') if isinstance(input_details, dict) else None,
        usage.get('cache_read_input_tokens'),
    )
    for val in candidates:
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
    return None


class TraceRecorder(BaseCallbackHandler):
    raise_error = True
    run_inline = True

    def __init__(self, path, secrets=()):
        self.path = path
        self.secrets = tuple(s for s in secrets if s)
        self.lock = threading.Lock()
        self.api_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.cached_tokens = 0
        self.responses_without_usage = 0
        self.transient_failures = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _clean(self, value):
        if hasattr(value, 'model_dump'):
            value = value.model_dump(mode='json')
        if isinstance(value, dict):
            return {str(k): ('[REDACTED]' if str(k).lower() in
                    {'api_key', 'authorization', 'password', 'access_token'} else self._clean(v))
                    for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._clean(v) for v in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, '[REDACTED]')
            return value
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return self._clean(str(value))

    def record(self, event, **data):
        entry = self._clean({'event': event, 'time': datetime.now(timezone.utc).isoformat(), **data})
        with self.lock:
            if event == 'api_request':
                self.api_calls += 1
            elif event == 'api_error' and data.get('transient'):
                self.transient_failures += 1
            elif event == 'api_response':
                if data.get('transient'):
                    self.transient_failures += 1
                body = data.get('body')
                usage = body.get('usage') if isinstance(body, dict) else None
                in_tok = usage.get('prompt_tokens') if isinstance(usage, dict) else None
                if not isinstance(in_tok, int) or isinstance(in_tok, bool):
                    in_tok = usage.get('input_tokens') if isinstance(usage, dict) else None
                out_tok = usage.get('completion_tokens') if isinstance(usage, dict) else None
                if not isinstance(out_tok, int) or isinstance(out_tok, bool):
                    out_tok = usage.get('output_tokens') if isinstance(usage, dict) else None
                if isinstance(in_tok, int) and not isinstance(in_tok, bool) and isinstance(out_tok, int) and not isinstance(out_tok, bool):
                    self.input_tokens += in_tok
                    self.output_tokens += out_tok
                    total = usage.get('total_tokens')
                    self.total_tokens += total if isinstance(total, int) and not isinstance(total, bool) else in_tok + out_tok
                    cached = _extract_cached_tokens(usage)
                    if cached is not None:
                        self.cached_tokens += cached
                elif 200 <= data.get('status', 0) < 300:
                    self.responses_without_usage += 1
            with self.path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def metrics(self):
        with self.lock:
            return dict(api_calls=self.api_calls, input_tokens=self.input_tokens,
                        output_tokens=self.output_tokens, total_tokens=self.total_tokens,
                        cached_tokens=self.cached_tokens,
                        responses_without_usage=self.responses_without_usage,
                        transient_failures=self.transient_failures)


    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        self.record('model_start', run_id=str(run_id), parent_run_id=str(parent_run_id) if parent_run_id else None,
                    messages=messages, invocation_params=kwargs.get('invocation_params', {}))

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        self.record('model_end', run_id=str(run_id), response=response)

    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self.record('model_error', run_id=str(run_id), error=str(error))

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs):
        self.record('tool_start', run_id=str(run_id), parent_run_id=str(parent_run_id) if parent_run_id else None,
                    tool=serialized.get('name'), input=inputs if inputs is not None else input_str)

    def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs):
        self.record('tool_end', run_id=str(run_id), output=output)

    def on_tool_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self.record('tool_error', run_id=str(run_id), error=str(error))


def _body(data):
    text = data.decode('utf-8', errors='replace')
    try:
        return json.loads(text)
    except ValueError:
        return text


API_SERVER_ERROR_EXIT_CODE = 75
DEFAULT_SERVER_ERROR_RETRIES = None
DEFAULT_SERVER_ERROR_RETRY_INTERVAL = 5.0
DEFAULT_AUTH_ERROR_RETRIES = None
DEFAULT_TRANSPORT_ERROR_RETRIES = 0


def _is_transient_auth_401(response):
    """Return True when HTTP 401 indicates an upstream transient OAuth pool failure."""
    if response.status_code != 401:
        return False
    text = response.content.decode("utf-8", errors="replace").lower()
    return "auth_unavailable" in text or "invalidated oauth token" in text


class APIServerError(RuntimeError):
    """Raised when the model API keeps returning HTTP 5xx after all retries are exhausted."""

    is_api_server_error = True

    def __init__(self, status_code, retries, message=""):
        self.status_code = status_code
        self.retries = retries
        super().__init__(
            message or f"Model API returned HTTP {status_code} after {retries} retries; aborting task"
        )


class TraceHTTPClient(httpx.Client):
    """Record each actual SDK HTTP attempt, including retries and errors."""

    def __init__(
        self,
        recorder,
        max_calls=None,
        *,
        server_error_retries=DEFAULT_SERVER_ERROR_RETRIES,
        server_error_retry_interval=DEFAULT_SERVER_ERROR_RETRY_INTERVAL,
        auth_error_retries=DEFAULT_AUTH_ERROR_RETRIES,
        transport_error_retries=DEFAULT_TRANSPORT_ERROR_RETRIES,
        rate_limit_max_wait_seconds=None,
        retry_backoff_max_interval=None,
        fallback_proxy=None,
        base_url=None,
        timeout=None,
    ):
        resolved_timeout = resolve_llm_timeout(base_url) if timeout is None else timeout
        resolved_proxy = resolve_fallback_proxy(fallback_proxy)
        super().__init__(timeout=resolved_timeout, follow_redirects=True, trust_env=(resolved_proxy is None))
        self.recorder = recorder
        self.max_calls = max_calls
        self.server_error_retries = None if server_error_retries is None else max(0, int(server_error_retries))
        self.server_error_retry_interval = float(server_error_retry_interval)
        self.auth_error_retries = None if auth_error_retries is None else max(0, int(auth_error_retries))
        self.transport_error_retries = None if transport_error_retries is None else max(0, int(transport_error_retries))
        self.rate_limit_max_wait_seconds = None if rate_limit_max_wait_seconds is None else max(0.0, float(rate_limit_max_wait_seconds))
        self.retry_backoff_max_interval = None if retry_backoff_max_interval is None else max(self.server_error_retry_interval, float(retry_backoff_max_interval))
        self._calls = 0
        self._transient_failures = 0
        self._retried_server_errors = 0
        self._calls_lock = threading.Lock()
        self._active_request_id = threading.local()
        self._proxy_fallback = ProxyFallbackHelper(
            fallback_proxy=resolved_proxy,
            follow_redirects=True,
            timeout=resolved_timeout,
            on_fallback=self._record_proxy_fallback,
        )

    def _record_proxy_fallback(self, proxy_url, exc):
        request_id = getattr(self._active_request_id, "value", None)
        clean_err = self.recorder._clean(str(exc)) if self.recorder else str(exc)
        if self.recorder:
            self.recorder.record(
                'api_proxy_fallback',
                request_id=request_id,
                proxy=proxy_url,
                error=clean_err,
            )
        print(f"[API proxy fallback] Proxy {proxy_url} failed ({clean_err}); switching to direct", flush=True)

    def close(self):
        try:
            self._proxy_fallback.close()
        finally:
            super().close()

    def _compute_retry_wait(self, retry_idx, response=None):
        if self.retry_backoff_max_interval is None:
            return self.server_error_retry_interval
        if response is not None:
            raw_ra = response.headers.get("retry-after")
            if raw_ra is not None:
                try:
                    ra_val = float(raw_ra.strip())
                    if ra_val > 0:
                        return min(self.retry_backoff_max_interval, max(self.server_error_retry_interval, ra_val))
                except ValueError:
                    pass
        exp = max(0, min(int(retry_idx) - 1, 6))
        return min(self.retry_backoff_max_interval, self.server_error_retry_interval * (2 ** exp))

    def _wait_for_retry(self, request_id, retry_kind, status_code, retry_idx, retry_max, *, error=None, wait_seconds=None):
        wait_s = self.server_error_retry_interval if wait_seconds is None else float(wait_seconds)
        with self._calls_lock:
            self._retried_server_errors += 1
        if self.recorder:
            payload = dict(
                request_id=request_id,
                status=status_code,
                retry=retry_idx,
                max_retries=retry_max,
                wait_seconds=wait_s,
            )
            if error is not None:
                payload["error"] = error
            self.recorder.record('api_retry', **payload)
        limit_label = "inf" if retry_max is None else str(retry_max)
        if status_code is not None:
            detail = f"HTTP {status_code}"
        else:
            clean_err = self.recorder._clean(error) if (self.recorder and error is not None) else error
            detail = clean_err or "transport error"
        print(
            f"[API {retry_kind}] {detail}; retrying in "
            f"{wait_s:g}s ({retry_idx}/{limit_label})...",
            flush=True,
        )
        time.sleep(wait_s)
        return wait_s

    @property
    def calls_made(self):
        with self._calls_lock:
            return self._calls

    @property
    def stage_calls_made(self):
        with self._calls_lock:
            return self._calls - self._transient_failures

    @property
    def remaining_calls(self):
        with self._calls_lock:
            if self.max_calls is None:
                return None
            return max(0, self.max_calls - (self._calls - self._retried_server_errors))

    def send(self, request, **kwargs):
        with self._calls_lock:
            if self.max_calls is not None and (self._calls - self._retried_server_errors) >= self.max_calls:
                if self.recorder:
                    self.recorder.record('api_limit', max_calls=self.max_calls)
                raise RuntimeError(f'Model API call limit reached ({self.max_calls})')
        request.read()
        attempt = 0
        auth_attempt = 0
        transport_attempt = 0
        rate_limit_waited = 0.0
        while True:
            with self._calls_lock:
                self._calls += 1
            request_id = uuid.uuid4().hex
            if self.recorder:
                self.recorder.record('api_request', request_id=request_id, method=request.method,
                                     path=request.url.path, body=_body(request.content))
            def _send_direct(req, **kw):
                resp = super(TraceHTTPClient, self).send(req, **kw)
                try:
                    resp.read()
                except Exception:
                    resp.close()
                    raise
                return resp

            self._active_request_id.value = request_id
            try:
                response = self._proxy_fallback.send(request, _send_direct, **kwargs)
                response.read()
            except Exception as exc:
                transient = isinstance(exc, httpx.TransportError)
                if transient:
                    with self._calls_lock:
                        self._transient_failures += 1
                if self.recorder:
                    self.recorder.record('api_error', request_id=request_id, error=str(exc), transient=transient)
                if transient and (self.transport_error_retries is None or transport_attempt < self.transport_error_retries):
                    transport_attempt += 1
                    self._wait_for_retry(
                        request_id, "transport", None, transport_attempt,
                        self.transport_error_retries, error=str(exc),
                    )
                    continue
                raise
            transient_auth = _is_transient_auth_401(response)
            transient_status = response.status_code in (408, 409, 429)
            transient = transient_status or response.status_code >= 500 or transient_auth
            if transient:
                with self._calls_lock:
                    self._transient_failures += 1
            if self.recorder:
                self.recorder.record('api_response', request_id=request_id, status=response.status_code,
                                     body=_body(response.content), transient=transient)
            retry_kind = None
            retry_idx = 0
            retry_max = None
            if transient_auth and (self.auth_error_retries is None or auth_attempt < self.auth_error_retries):
                auth_attempt += 1
                retry_kind, retry_idx, retry_max = "401", auth_attempt, self.auth_error_retries
            elif (transient_status or 500 <= response.status_code < 600) and self.server_error_retries != 0:
                if (
                    response.status_code == 429
                    and self.rate_limit_max_wait_seconds is not None
                    and rate_limit_waited >= self.rate_limit_max_wait_seconds
                ):
                    if self.recorder:
                        self.recorder.record(
                            'api_server_abort',
                            request_id=request_id,
                            status=429,
                            retries=attempt,
                            waited_seconds=rate_limit_waited,
                        )
                    raise APIServerError(
                        429,
                        attempt,
                        f"Model API returned HTTP 429 after waiting {rate_limit_waited:.1f}s across {attempt} retries; aborting task",
                    )
                if self.server_error_retries is None or attempt < self.server_error_retries:
                    attempt += 1
                    retry_kind = str(response.status_code) if transient_status else "5xx"
                    retry_idx, retry_max = attempt, self.server_error_retries
                elif 500 <= response.status_code < 600:
                    if self.recorder:
                        self.recorder.record(
                            'api_server_abort',
                            request_id=request_id,
                            status=response.status_code,
                            retries=self.server_error_retries,
                        )
                    raise APIServerError(response.status_code, self.server_error_retries)
            if retry_kind is not None:
                wait_s = self._compute_retry_wait(retry_idx, response)
                if response.status_code == 429 and self.rate_limit_max_wait_seconds is not None:
                    rem_wait = max(0.0, self.rate_limit_max_wait_seconds - rate_limit_waited)
                    wait_s = min(wait_s, rem_wait)
                waited = self._wait_for_retry(
                    request_id, retry_kind, response.status_code, retry_idx, retry_max, wait_seconds=wait_s,
                )
                if response.status_code == 429:
                    rate_limit_waited += waited
                continue
            return response


class RoleTraceCallback(BaseCallbackHandler):
    """Forward LangChain callback events to TraceRecorder tagged with agent_role."""

    raise_error = True
    run_inline = True

    def __init__(self, recorder: TraceRecorder, role: str, attempt: int = 1):
        self.recorder = recorder
        self.role = role
        self.attempt = attempt

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        self.recorder.record(
            'model_start',
            agent_role=self.role,
            attempt=self.attempt,
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            messages=messages,
            invocation_params=kwargs.get('invocation_params', {}),
        )

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        self.recorder.record('model_end', agent_role=self.role, attempt=self.attempt, run_id=str(run_id), response=response)

    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self.recorder.record('model_error', agent_role=self.role, attempt=self.attempt, run_id=str(run_id), error=str(error))

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs):
        self.recorder.record(
            'tool_start',
            agent_role=self.role,
            attempt=self.attempt,
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            tool=serialized.get('name'),
            input=inputs if inputs is not None else input_str,
        )

    def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs):
        self.recorder.record('tool_end', agent_role=self.role, attempt=self.attempt, run_id=str(run_id), output=output)

    def on_tool_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self.recorder.record('tool_error', agent_role=self.role, attempt=self.attempt, run_id=str(run_id), error=str(error))
