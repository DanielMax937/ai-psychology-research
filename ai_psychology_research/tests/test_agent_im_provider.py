import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "framework"))

from models import ModelClient, ModelConfig


def _config() -> ModelConfig:
    return ModelConfig(
        name="codex-login/gpt-5.5",
        provider="agent-im-codex",
        api_key="real-key-that-must-not-be-forwarded",
        base_url="http://127.0.0.1:3300/v1",
        max_tokens=32,
    )


@patch("openai.OpenAI")
def test_agent_im_provider_is_loopback_safe(mock_openai):
    ModelClient(_config())

    kwargs = mock_openai.call_args.kwargs
    assert kwargs["api_key"] == "local-only"
    assert kwargs["base_url"] == "http://127.0.0.1:3300/v1"
    assert kwargs["http_client"]._trust_env is False


@patch("openai.OpenAI")
def test_agent_im_result_has_explicit_provider_label(mock_openai):
    completion = MagicMock()
    completion.chat.completions.create.return_value = iter(
        [{"choices": [{"delta": {"content": "ok"}}]}]
    )
    mock_openai.return_value = completion

    result = ModelClient(_config()).call("hello")

    assert result.response == "ok"
    assert result.model == "Agent-im/Codex (codex-login/gpt-5.5)"
