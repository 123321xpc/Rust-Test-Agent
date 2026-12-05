from __future__ import annotations

from unittest.mock import ANY, MagicMock, Mock, patch

import pytest

from sweagent.agent.models import ModelArguments, OpenAIModel, get_model, resolve_api_env


@pytest.fixture()
def openai_mock_client():
    model = Mock()
    response = Mock()
    choice = Mock()
    choice.message.content = "test"
    response.choices = [choice]
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 10
    model.chat.completions.create = MagicMock(return_value=response)

    return model


TEST_HISTORY = [{"role": "system", "content": "Hello, how are you?"}]


def test_openai_model(openai_mock_client):
    for model_name in list(OpenAIModel.MODELS) + list(OpenAIModel.SHORTCUTS):
        TEST_MODEL_ARGUMENTS = ModelArguments(model_name)
        with patch("sweagent.agent.models.keys_config"), patch("sweagent.agent.models.OpenAI"):
            model = OpenAIModel(TEST_MODEL_ARGUMENTS, [])
        model.client = openai_mock_client
        model.query(TEST_HISTORY)


def test_configured_openai_compatible_model(monkeypatch):
    monkeypatch.setenv("MODEL", "custom-model")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/v1")
    with patch("sweagent.agent.models.OpenAI") as client:
        model = get_model(ModelArguments("configured"))
    assert model.api_model == "custom-model"
    client.assert_called_once_with(api_key="test-key", base_url="https://example.com/v1",
                                   http_client=ANY, max_retries=0)


def test_configured_model_defaults_to_yj_and_supports_api_limit(monkeypatch):
    for key in ("MODEL", "API_KEY", "BASE_URL", "API_LIMIT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("YJ_BASE_URL", "https://yj.example/v1")
    monkeypatch.setenv("YJ_API_KEY", "yj-key")
    monkeypatch.setenv("YJ_MODEL", "yj-model")
    monkeypatch.setenv("OLLAMA_1_BASE_URL", "https://ollama1.example/v1")
    monkeypatch.setenv("OLLAMA_1_API_KEY", "ollama1-key")
    monkeypatch.setenv("OLLAMA_1_MODEL", "ollama1-model")
    monkeypatch.setenv("OLLAMA_2_BASE_URL", "https://ollama2.example/v1")
    monkeypatch.setenv("OLLAMA_2_API_KEY", "ollama2-key")
    monkeypatch.setenv("OLLAMA_2_MODEL", "ollama2-model")
    resolve_api_env(api_limit=42)
    with patch("sweagent.agent.models.OpenAI") as client:
        model = get_model(ModelArguments("configured"))
    assert model.api_model == "yj-model"
    assert model.api_budget.limit == 42
    client.assert_called_once_with(api_key="yj-key", base_url="https://yj.example/v1",
                                   http_client=ANY, max_retries=0)

    resolve_api_env(api="ollama1", api_limit=15)
    with patch("sweagent.agent.models.OpenAI") as client2:
        ollama1_model = get_model(ModelArguments("configured"))
    assert ollama1_model.api_model == "ollama1-model"
    assert ollama1_model.api_budget.limit == 15
    client2.assert_called_once_with(api_key="ollama1-key", base_url="https://ollama1.example/v1",
                                    http_client=ANY, max_retries=0)

    resolve_api_env(api="ollama2", api_limit=20)
    with patch("sweagent.agent.models.OpenAI") as client3:
        ollama2_model = get_model(ModelArguments("configured"))
    assert ollama2_model.api_model == "ollama2-model"
    assert ollama2_model.api_budget.limit == 20
    client3.assert_called_once_with(api_key="ollama2-key", base_url="https://ollama2.example/v1",
                                    http_client=ANY, max_retries=0)


def test_resolve_api_env_model_override_and_validation(monkeypatch):
    for key in ("MODEL", "API_KEY", "BASE_URL", "API_LIMIT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("YJ_BASE_URL", "https://yj.example/v1")
    monkeypatch.setenv("YJ_API_KEY", "yj-key")
    monkeypatch.setenv("YJ_MODEL", "yj-model")
    monkeypatch.setenv("OLLAMA_1_BASE_URL", "https://ollama1.example/v1")
    monkeypatch.setenv("OLLAMA_1_API_KEY", "ollama1-key")
    monkeypatch.setenv("OLLAMA_1_MODEL", "ollama1-model")
    monkeypatch.setenv("OLLAMA_2_BASE_URL", "https://ollama2.example/v1")
    monkeypatch.setenv("OLLAMA_2_API_KEY", "ollama2-key")
    monkeypatch.setenv("OLLAMA_2_MODEL", "ollama2-model")

    resolve_api_env(model="custom-yj")
    with patch("sweagent.agent.models.OpenAI"):
        assert get_model(ModelArguments("configured")).api_model == "custom-yj"

    resolve_api_env(api="ollama1", model="custom-ollama1")
    with patch("sweagent.agent.models.OpenAI"):
        assert get_model(ModelArguments("configured")).api_model == "custom-ollama1"

    resolve_api_env(api="ollama2", model="custom-ollama2")
    with patch("sweagent.agent.models.OpenAI"):
        assert get_model(ModelArguments("configured")).api_model == "custom-ollama2"

    with pytest.raises(ValueError, match="--api must be one of yj, ollama1, ollama2"):
        resolve_api_env(api="ollama")

    monkeypatch.setenv("API_KEY", "env-key")
    monkeypatch.setenv("MODEL", "env-default")
    resolve_api_env(model="env-override")
    with patch("sweagent.agent.models.OpenAI"):
        assert get_model(ModelArguments("configured")).api_model == "env-override"

    with pytest.raises(ValueError, match="--model must not be empty"):
        resolve_api_env(model="   ")


def test_openai_model_raises_api_server_error_on_5xx(monkeypatch):
    import httpx
    from openai import InternalServerError
    from sweagent.agent.models import APIServerError

    monkeypatch.setenv("MODEL", "custom-model")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/v1")
    req = httpx.Request("POST", "https://example.com/v1/chat/completions")
    resp = httpx.Response(503, request=req)
    err = InternalServerError("service unavailable", response=resp, body=None)

    with patch("sweagent.agent.models.OpenAI") as client_cls:
        model = get_model(ModelArguments("configured"))
        model._query_with_retry = MagicMock(side_effect=err)
        with pytest.raises(APIServerError) as exc_info:
            model.query(TEST_HISTORY)
    assert exc_info.value.is_api_server_error is True
    assert exc_info.value.status_code == 503
    client_cls.assert_called_once()


def test_main_exits_75_on_api_server_error(tmp_path, monkeypatch):
    from pathlib import Path
    import run as swe_run
    from sweagent.agent.agents import AgentArguments
    from sweagent.agent.models import APIServerError
    from sweagent.environment.swe_env import EnvironmentArguments
    from multi_swe_bench.harness.build_dataset import CliArgs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL", "custom-model")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/v1")
    pr_file = tmp_path / "task.jsonl"
    pr_file.write_text("", encoding="utf-8")

    args = swe_run.ScriptArguments(
        environment=EnvironmentArguments(
            cli_args=CliArgs(
                workdir=tmp_path / "work",
                repo_dir=None,
                pr_file=pr_file,
                need_clone=False,
                max_workers_build_image=1,
                max_workers_run_instance=1,
                clear_env=False,
                global_env=[],
            )
        ),
        agent=AgentArguments(model=ModelArguments("configured"), config_file=Path(__file__).parents[1] / "config/jifang-ripgrep.yaml"),
        actions=swe_run.ActionsArguments(),
        print_config=False,
    )
    with patch("sweagent.agent.models.OpenAI"), patch("sweagent.environment.swe_env.get_instances", return_value={"a__b-1": Mock()}):
        m = swe_run.Main(args)
    m.env.container = Mock()
    m.env.close = Mock()
    m.run = MagicMock(side_effect=APIServerError(503, "503"))
    with pytest.raises(SystemExit) as exc_info:
        m.main()
    assert exc_info.value.code == 75
    m.env.close.assert_called_once()


def test_budget_http_client_retries_5xx_every_5s_without_consuming_extra_budget(monkeypatch):
    import httpx
    from sweagent.agent.models import BudgetHTTPClient

    monkeypatch.setenv("MODEL", "custom-model")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("API_LIMIT", "3")
    with patch("sweagent.agent.models.OpenAI"):
        model = get_model(ModelArguments("configured"))

    sleeps = []
    monkeypatch.setattr("sweagent.agent.models.time.sleep", sleeps.append)
    client = BudgetHTTPClient(model)
    responses = iter([
        httpx.Response(502, json={"error": "bad gateway"}),
        httpx.Response(503, json={"error": "unavailable"}),
        httpx.Response(504, json={"error": "timeout"}),
        httpx.Response(520, json={"error": "cf"}),
        httpx.Response(200, json={"ok": True}),
    ])
    client._transport = httpx.MockTransport(lambda request: next(responses))
    client._mounts = {}
    try:
        res = client.post("https://example.com/v1/chat/completions", json={})
        assert res.status_code == 200
        assert res.json() == {"ok": True}
    finally:
        client.close()
    assert sleeps == [5.0, 5.0, 5.0, 5.0]
    assert model.api_budget.count == 1
    assert model.api_budget.failed_requests == 4


def test_budget_http_client_retries_401_and_5xx_every_5s_without_consuming_extra_budget(monkeypatch):
    import httpx
    from sweagent.agent.models import BudgetHTTPClient

    monkeypatch.setenv("MODEL", "custom-model")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("API_LIMIT", "3")
    with patch("sweagent.agent.models.OpenAI"):
        model = get_model(ModelArguments("configured"))

    sleeps = []
    monkeypatch.setattr("sweagent.agent.models.time.sleep", sleeps.append)
    client = BudgetHTTPClient(model)
    responses = iter([
        httpx.Response(401, json={"error": {"message": "Encountered invalidated oauth token for user, failing request"}}),
        httpx.Response(401, json={"error": {"message": "Encountered invalidated oauth token for user, failing request"}}),
        httpx.Response(401, json={"error": {"message": "unauthorized"}}),
        httpx.Response(401, json={"error": {"message": "unauthorized"}}),
        httpx.Response(503, json={"error": "unavailable"}),
        httpx.Response(200, json={"ok": True}),
    ])
    client._transport = httpx.MockTransport(lambda request: next(responses))
    client._mounts = {}
    try:
        res = client.post("https://example.com/v1/chat/completions", json={})
        assert res.status_code == 200
        assert res.json() == {"ok": True}
    finally:
        client.close()
    assert sleeps == [5.0, 5.0, 5.0, 5.0, 5.0]
    assert model.api_budget.count == 1
    assert model.api_budget.failed_requests == 5


def test_budget_http_client_sticky_fallback_on_transport_error(monkeypatch):
    import httpx
    from sweagent.agent.models import BudgetHTTPClient

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RUSTBENCH_FALLBACK_PROXY", "http://127.0.0.1:11322")
    monkeypatch.setenv("MODEL", "custom-model")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("API_LIMIT", "5")
    with patch("sweagent.agent.models.OpenAI"):
        model = get_model(ModelArguments("configured"))

    direct_calls = []
    proxy_calls = []

    class FakeProxyClient:
        def send(self, request, **kwargs):
            proxy_calls.append(request.url.path)
            return httpx.Response(200, request=request, json={"ok": len(proxy_calls)})

        def close(self):
            pass

    client = BudgetHTTPClient(model)
    client._proxy_fallback._proxy_client_factory = lambda **kw: FakeProxyClient()
    client._transport = httpx.MockTransport(
        lambda req: (
            direct_calls.append(req.url.path)
            or (_ for _ in ()).throw(httpx.ConnectError("direct down", request=req))
        )
    )
    client._mounts = {}
    try:
        r1 = client.post("https://example.com/v1/chat/completions", json={"turn": 1})
        r2 = client.post("https://example.com/v1/chat/completions", json={"turn": 2})
        assert r1.json() == {"ok": 1}
        assert r2.json() == {"ok": 2}
    finally:
        client.close()
    assert len(direct_calls) == 1
    assert proxy_calls == ["/v1/chat/completions", "/v1/chat/completions"]
    assert model.api_budget.count == 2
    assert model.api_budget.failed_requests == 0
