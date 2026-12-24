"""Thin wrappers around the chat models (Claude or Groq), plus the question-rewriting
helper. ``make_llm`` picks the client for the configured provider."""

import json
import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from . import prompts
from .config import Config
from .errors import ConfigurationError, LLMError, QuotaExceededError, RAGError
from .logging_utils import timed

logger = logging.getLogger(__name__)

# Groq names the exhausted limit: "... on tokens per day (TPD) ..." or "(RPD)"
_DAILY_LIMIT_RE = re.compile(r"per day|\((?:TPD|RPD)\)", re.I)
_RETRY_IN_RE = re.compile(r"try again in ([\dhms.]+?)(?:\.\s|\.?$|\s)", re.I)


def _is_daily_quota(exc: Exception) -> bool:
    """A 429 for a per-day limit. Per-minute limits clear by themselves, so the client's
    retries handle those."""
    return getattr(exc, "status_code", None) == 429 and bool(_DAILY_LIMIT_RE.search(str(exc)))


def _whole_seconds(duration: str) -> str:
    """'6m37.871999999s' -> '6m37s'."""
    return re.sub(r"\.\d+s$", "s", duration)


class CompletionModel(Protocol):
    """Anything that turns a prompt into text. Tests pass a fake that implements this."""

    def complete(self, prompt: str) -> str: ...


@runtime_checkable
class StreamingModel(Protocol):
    """A model that can also hand back its reply in pieces as it is generated."""

    def complete(self, prompt: str) -> str: ...

    def stream(self, prompt: str) -> Iterator[str]: ...


def parse_json_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in a model reply, tolerating markdown fences and chatter."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = text.find("{")
    while start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        return value if isinstance(value, dict) else None
    return None


class LLMClient:
    """Groq chat model with a request timeout and automatic retries. (For Claude, see
    ``ClaudeClient``; ``make_llm`` picks one.)

    The Groq SDK retries rate limits (429), timeouts and server errors with exponential
    backoff and honours the server's Retry-After header. When every retry fails, the
    error surfaces as ``LLMError`` with the cause attached.
    """

    def __init__(self, config: Config, api_key: str | None = None, model: str | None = None):
        api_key = api_key or config.groq_api_key_value()
        if not api_key:
            raise ConfigurationError(
                "No Groq API key. Set GROQ_API_KEY in your environment or .env file."
            )
        from langchain_groq import ChatGroq  # imported here so tests don't need it loaded

        self.model_name = model or config.llm_model
        self._retries = config.llm_max_retries
        self._llm = ChatGroq(  # type: ignore[call-arg]
            model=self.model_name,
            temperature=config.temperature,
            api_key=api_key,
            timeout=config.llm_timeout,
            max_retries=config.llm_max_retries,
        )

    def _failed(self, exc: Exception) -> LLMError:
        logger.error("llm call failed", extra={"model": self.model_name, "error": repr(exc)})
        if _is_daily_quota(exc):
            wait = _RETRY_IN_RE.search(str(exc))
            return QuotaExceededError(
                f"The daily usage limit for {self.model_name} is used up"
                + (f" (Groq says to try again in {_whole_seconds(wait.group(1))})" if wait else "")
                + ". Try again later, or use another model: limits are per model."
            )
        return LLMError(
            f"The {self.model_name} request failed after {self._retries} retries: {exc}"
        )

    def complete(self, prompt: str) -> str:
        import groq

        with timed() as t:
            try:
                message = self._llm.invoke(prompt)
            except groq.APIError as exc:
                raise self._failed(exc) from exc
        usage: dict[str, Any] = getattr(message, "usage_metadata", None) or {}
        logger.info(
            "llm call",
            extra={
                "model": self.model_name,
                "latency_ms": t["ms"],
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            },
        )
        return self._to_text(message.content)

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield the reply in pieces as the model produces it."""
        import groq

        start = time.perf_counter()
        first_token_ms: float | None = None
        try:
            for chunk in self._llm.stream(prompt):
                text = self._to_text(chunk.content, strip=False)
                if text:
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - start) * 1000, 1)
                    yield text
        except groq.APIError as exc:
            raise self._failed(exc) from exc
        logger.info(
            "llm stream",
            extra={
                "model": self.model_name,
                "first_token_ms": first_token_ms,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        )

    @staticmethod
    def _to_text(content: Any, strip: bool = True) -> str:
        if isinstance(content, list):  # some models return content blocks
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return str(content).strip() if strip else str(content)


# Models that accept server-side refusal fallbacks (fallbacks="default")
_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that reject the effort setting
_NO_EFFORT_MODELS = {"claude-haiku-4-5", "claude-sonnet-4-5"}


class ClaudeClient:
    """Claude via the official ``anthropic`` SDK, with a timeout and automatic retries.

    The SDK retries rate limits, timeouts and server errors itself; when every retry
    fails, the error surfaces as ``LLMError``. Thinking is left at the model's default
    (adaptive on current models) and its depth is set by ``claude_effort``. When Claude's
    safety classifiers decline a request, a server-side fallback re-runs it on the model
    Anthropic recommends, within the same call.
    """

    def __init__(self, config: Config, api_key: str | None = None, model: str | None = None):
        import anthropic  # imported here so the Groq setup doesn't need it

        api_key = api_key or config.anthropic_api_key_value()
        self.model_name = model or config.model_name()
        self._retries = config.llm_max_retries
        self._effort = config.claude_effort
        try:
            # without a key the SDK falls back to `ant auth login` credentials
            self._client = anthropic.Anthropic(
                api_key=api_key, timeout=config.llm_timeout, max_retries=config.llm_max_retries
            )
        except anthropic.AnthropicError as exc:
            raise ConfigurationError(
                "No Anthropic API key. Set ANTHROPIC_API_KEY in your environment or .env file."
            ) from exc

    def _params(self, prompt: str, max_tokens: int) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.model_name not in _NO_EFFORT_MODELS:
            params["output_config"] = {"effort": self._effort}
        if self.model_name in _FALLBACK_MODELS:
            params["betas"] = [_FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    def _failed(self, exc: Exception) -> RAGError:
        import anthropic

        logger.error("llm call failed", extra={"model": self.model_name, "error": repr(exc)})
        if isinstance(exc, anthropic.AuthenticationError):
            return ConfigurationError(
                "The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in your .env file."
            )
        if isinstance(exc, anthropic.PermissionDeniedError):
            return ConfigurationError(f"This Anthropic API key can't use {self.model_name}.")
        if isinstance(exc, anthropic.NotFoundError):
            return ConfigurationError(f"Unknown Claude model: {self.model_name}.")
        if isinstance(exc, anthropic.RateLimitError):
            return LLMError(
                f"Claude is rate limiting requests (still after {self._retries} retries). "
                "Wait a minute and try again."
            )
        if isinstance(exc, anthropic.APIStatusError):
            return LLMError(f"The {self.model_name} request failed ({exc.status_code}): {exc}")
        if isinstance(exc, anthropic.APIConnectionError):
            return LLMError(f"Couldn't reach the Claude API after {self._retries} retries: {exc}")
        return LLMError(f"The {self.model_name} request failed: {exc}")

    def _check(self, message: Any) -> None:
        if message.stop_reason == "refusal":
            raise LLMError("Claude declined to answer this request. Try rephrasing it.")
        if message.stop_reason == "max_tokens":
            logger.warning("llm reply hit max_tokens", extra={"model": self.model_name})

    def _log_usage(self, message: Any, event: str, **extra: Any) -> None:
        usage = getattr(message, "usage", None)
        logger.info(
            event,
            extra={
                "model": self.model_name,
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                **extra,
            },
        )

    def complete(self, prompt: str) -> str:
        import anthropic

        with timed() as t:
            try:
                message = self._client.beta.messages.create(**self._params(prompt, 16000))
            except anthropic.APIError as exc:
                raise self._failed(exc) from exc
        self._check(message)
        self._log_usage(message, "llm call", latency_ms=t["ms"])
        return "".join(b.text for b in message.content if b.type == "text").strip()

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield the reply's text in pieces as the model produces it."""
        import anthropic

        start = time.perf_counter()
        first_token_ms: float | None = None
        try:
            with self._client.beta.messages.stream(**self._params(prompt, 32000)) as stream:
                for text in stream.text_stream:
                    if text:
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - start) * 1000, 1)
                        yield text
                message = stream.get_final_message()
        except anthropic.APIError as exc:
            raise self._failed(exc) from exc
        self._check(message)
        self._log_usage(
            message,
            "llm stream",
            first_token_ms=first_token_ms,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )


def make_llm(
    config: Config, api_key: str | None = None, model: str | None = None
) -> "ClaudeClient | LLMClient":
    """The chat model client for the configured provider (see ``Config.provider``)."""
    if config.provider() == "claude":
        return ClaudeClient(config, api_key, model)
    return LLMClient(config, api_key, model)


def make_judge(config: Config) -> "ClaudeClient | LLMClient":
    """The evaluation judge. ``judge_model`` picks its provider by name: a ``claude-*``
    model is Claude, any other name is a Groq model. Unset, the judge is the answer model.
    So answers from one provider can be graded by the other, e.g. by the judge an
    earlier run used, which keeps before-and-after numbers comparable."""
    model = config.judge_model
    if not model:
        return make_llm(config)
    if model.startswith("claude"):
        return ClaudeClient(config, model=model)
    return LLMClient(config, model=model)


@dataclass
class Rewrite:
    standalone: str  # the question with conversation context filled in
    keywords: str | None  # document-style keyword query, None when expansion is off


class QueryRewriter:
    """Uses the LLM to reshape questions before searching, in at most one call."""

    def __init__(self, llm: CompletionModel):
        self._llm = llm

    def keyword_query(self, question: str) -> str:
        return self._llm.complete(prompts.keyword_rewrite(question))

    def standalone_question(self, history: str, question: str) -> str:
        if not history:
            return question
        return self._llm.complete(prompts.standalone_question(history, question)) or question

    def rewrite(self, question: str, history: str = "", expand: bool = True) -> Rewrite:
        """Standalone question plus keyword query. LLM calls: 0 or 1, never 2."""
        if not history:
            keywords = self.keyword_query(question) if expand else ""
            return Rewrite(question, keywords or None)
        if not expand:
            return Rewrite(self.standalone_question(history, question), None)

        reply = self._llm.complete(prompts.standalone_and_keywords(history, question))
        data = parse_json_object(reply) or {}
        standalone = str(data.get("standalone") or "").strip()
        keywords = str(data.get("keywords") or "").strip()
        if not standalone:
            logger.warning("follow-up rewrite was not valid JSON; using the raw reply")
            standalone = reply.strip() or question
        return Rewrite(standalone, keywords or None)
