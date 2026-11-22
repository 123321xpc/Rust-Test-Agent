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
