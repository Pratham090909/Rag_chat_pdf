"""The Claude client and provider selection, with the SDK's HTTP calls replaced by fakes."""

from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from rag_pdf import Config
from rag_pdf.errors import ConfigurationError, LLMError
from rag_pdf.llm import ClaudeClient, LLMClient, make_judge, make_llm


def _message(text="Hello", stop_reason="end_turn"):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class FakeStream:
    def __init__(self, pieces, message):
        self.text_stream = iter(pieces)
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class FakeMessages:
    def __init__(self, reply=None, error=None, pieces=("He", "llo")):
        self.reply = reply or _message()
        self.error = error
        self.pieces = pieces
        self.calls: list[dict] = []

    def create(self, **params):
        self.calls.append(params)
        if self.error:
            raise self.error
        return self.reply

    def stream(self, **params):
        self.calls.append(params)
        if self.error:
            raise self.error
        return FakeStream(self.pieces, self.reply)


def _client(messages: FakeMessages, **config) -> ClaudeClient:
    cfg = Config(_env_file=None, anthropic_api_key="sk-ant-test", llm_provider="claude", **config)
    client = ClaudeClient(cfg)
    client._client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return client


def _status_error(cls, status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(status, request=request), body=None)


# ---------------------------------------------------------------- provider choice


def test_groq_is_the_default_even_with_an_anthropic_key():
    cfg = Config(_env_file=None, anthropic_api_key="sk-ant-x", groq_api_key="gsk_x")
    assert cfg.provider() == "groq" and cfg.api_key() == "gsk_x"
    assert isinstance(make_llm(cfg), LLMClient)


def test_auto_picks_claude_when_an_anthropic_key_is_set():
    cfg = Config(
        _env_file=None, anthropic_api_key="sk-ant-x", groq_api_key="gsk_x", llm_provider="auto"
    )
    assert cfg.provider() == "claude" and cfg.api_key() == "sk-ant-x"
    assert cfg.model_name() == "claude-opus-5-5"
    assert isinstance(make_llm(cfg), ClaudeClient)


def test_auto_picks_groq_without_an_anthropic_key():
    cfg = Config(_env_file=None, groq_api_key="gsk_x", llm_provider="auto")
    assert cfg.provider() == "groq" and cfg.model_name() == "openai/gpt-oss-120b"
    assert isinstance(make_llm(cfg), LLMClient)


def test_provider_can_be_forced():
    cfg = Config(_env_file=None, anthropic_api_key="sk-ant-x", llm_provider="groq")
    assert cfg.provider() == "groq" and cfg.api_key() is None


def test_a_claude_model_name_in_llm_model_is_used_for_claude():
    cfg = Config(
        _env_file=None, anthropic_api_key="k", llm_model="claude-sonnet-5-5", llm_provider="claude"
    )
    assert cfg.model_name() == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    ("judge_model", "client", "model"),
    [
        (None, ClaudeClient, "claude-opus-5-5"),  # unset: the answer model (Claude here)
        ("openai/gpt-oss-20b", LLMClient, "openai/gpt-oss-20b"),  # Groq judge, Claude answers
        ("claude-haiku-5-5", ClaudeClient, "claude-haiku-5-5"),
    ],
)
def test_the_judge_provider_follows_the_judge_model_name(judge_model, client, model):
    cfg = Config(
        _env_file=None,
        anthropic_api_key="sk-ant-x",
        groq_api_key="gsk_x",
        llm_provider="claude",
        judge_model=judge_model,
    )
    judge = make_judge(cfg)
    assert isinstance(judge, client) and judge.model_name == model


def test_anthropic_key_comes_from_the_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=from_file\nRAG_LLM_PROVIDER=claude\n")
    cfg = Config(_env_file=env)
    assert cfg.provider() == "claude" and cfg.api_key() == "from_file"
    assert "from_file" not in repr(cfg)


# ---------------------------------------------------------------- requests


def test_complete_returns_only_the_text_blocks():
    messages = FakeMessages()
    assert _client(messages).complete("hi") == "Hello"
    params = messages.calls[0]
    assert params["model"] == "claude-opus-5-5"
    assert params["messages"] == [{"role": "user", "content": "hi"}]
    assert params["output_config"] == {"effort": "medium"}
    assert params["fallbacks"] == "default"
    assert params["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in params and "thinking" not in params


def test_effort_is_configurable():
    messages = FakeMessages()
    _client(messages, claude_effort="low").complete("hi")
    assert messages.calls[0]["output_config"] == {"effort": "low"}


def test_no_fallbacks_for_models_without_them():
    messages = FakeMessages()
    _client(messages, llm_model="claude-haiku-5-5").complete("hi")
    assert "fallbacks" not in messages.calls[0] and "betas" not in messages.calls[0]


def test_stream_yields_the_pieces():
    assert list(_client(FakeMessages()).stream("hi")) == ["He", "llo"]


def test_a_refusal_is_an_error():
    messages = FakeMessages(reply=_message("", stop_reason="refusal"))
    with pytest.raises(LLMError, match="declined"):
        _client(messages).complete("hi")
    with pytest.raises(LLMError, match="declined"):
        list(_client(messages).stream("hi"))


@pytest.mark.parametrize(
    ("error", "expected", "match"),
    [
        (_status_error(anthropic.AuthenticationError, 401), ConfigurationError, "rejected"),
        (_status_error(anthropic.NotFoundError, 404), ConfigurationError, "Unknown"),
        (_status_error(anthropic.RateLimitError, 429), LLMError, "rate limiting"),
        (_status_error(anthropic.InternalServerError, 500), LLMError, "500"),
        (
            anthropic.APIConnectionError(
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            LLMError,
            "reach",
        ),
    ],
)
def test_api_errors_become_rag_errors(error, expected, match):
    with pytest.raises(expected, match=match):
        _client(FakeMessages(error=error)).complete("hi")
