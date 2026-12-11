"""Standard-library OpenAI-compatible Chat Completions client for baseline evaluation."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class OpenAIChatConfig:
    """Connection and sampling parameters for an OpenAI-compatible endpoint."""

    base_url: str
    model: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_s: float = 120.0
    max_retries: int = 3
    extra_body: dict[str, Any] | None = None
    stream: bool = False
    max_model_len: int | None = None
    prompt_token_margin: int = 64
    prompt_token_counter: Callable[[list[dict[str, str]]], int] | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    api_key_provider: Callable[[], str] | None = field(
        default=None,
        compare=False,
        repr=False,
    )


@dataclass(frozen=True)
class ChatCompletionOutput:
    """Normalized model reply text, finish reason, and optional token usage counters."""

    raw_response_text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


def _normalize_finish_reason(raw: Any) -> str | None:
    """Return a non-empty finish reason string or ``None`` when absent."""
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            return cleaned
    return None


def resolve_chat_completions_url(base_url: str) -> str:
    """Normalize a base URL into an OpenAI ``/chat/completions`` URL."""
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if (
        clean.endswith("/v1")
        or clean.endswith("/endpoints/openapi")
        or clean.endswith("/openai")
    ):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def normalize_message_response(message: dict[str, Any]) -> str:
    """Combine content and reasoning fields cleanly for downstream extraction."""
    content = message.get("content")
    content_str = content if isinstance(content, str) else ""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    reasoning_str = reasoning if isinstance(reasoning, str) else ""

    if reasoning_str.strip() and content_str.strip():
        if (
            "<|channel>thought" in content_str
            or "<|thought>" in content_str
            or "<think>" in content_str
        ):
            return content_str
        return f"<|channel>thought\n{reasoning_str}\n<channel|>\n{content_str}"
    if reasoning_str.strip() and not content_str.strip():
        return f"<|channel>thought\n{reasoning_str}"
    return content_str


def _consume_sse_chat_completion(resp: Any) -> ChatCompletionOutput:
    """Aggregate an OpenAI SSE chat completion stream into a single normalized reply."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    prompt_toks: int | None = None
    comp_toks: int | None = None
    finish_reason: str | None = None

    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        event = json.loads(data_str)
        usage = event.get("usage")
        if isinstance(usage, dict):
            p_tok = usage.get("prompt_tokens")
            c_tok = usage.get("completion_tokens")
            if isinstance(p_tok, int):
                prompt_toks = p_tok
            if isinstance(c_tok, int):
                comp_toks = c_tok

        choices = event.get("choices") or []
        if not choices:
            continue
        choice0 = choices[0]
        if not isinstance(choice0, dict):
            continue
        chunk_finish_reason = _normalize_finish_reason(choice0.get("finish_reason"))
        if chunk_finish_reason is not None:
            finish_reason = chunk_finish_reason
        delta = choice0.get("delta")
        if not isinstance(delta, dict):
            continue
        delta_content = delta.get("content")
        if isinstance(delta_content, str) and delta_content:
            content_parts.append(delta_content)
        delta_reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(delta_reasoning, str) and delta_reasoning:
            reasoning_parts.append(delta_reasoning)

    merged_content = "".join(content_parts)
    merged_reasoning = "".join(reasoning_parts)
    if not merged_content and not merged_reasoning:
        raise RuntimeError("OpenAI SSE stream ended with no assistant content or reasoning")

    text = normalize_message_response(
        {"content": merged_content, "reasoning_content": merged_reasoning}
    )
    return ChatCompletionOutput(
        raw_response_text=text,
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        finish_reason=finish_reason,
    )


def _retry_delay_seconds(attempt: int, retry_after_header: str | None = None) -> float:
    """Compute retry delay, honoring numeric Retry-After headers capped at 60 seconds."""
    if retry_after_header:
        try:
            parsed = float(retry_after_header.strip())
            if parsed > 0:
                return min(60.0, parsed)
        except ValueError:
            pass
    return min(30.0, 1.0 * (2**attempt))


def call_chat_completion_n(
    messages: list[dict[str, str]],
    config: OpenAIChatConfig,
    *,
    n: int = 1,
) -> list[ChatCompletionOutput]:
    """Send a non-streaming chat completion request returning ``n`` parallel choices."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if n == 1:
        return [call_chat_completion(messages, config)]
    if config.stream:
        raise ValueError("call_chat_completion_n does not support stream=True when n > 1")

    effective_max_tokens = resolve_effective_max_tokens(messages, config)
    url = resolve_chat_completions_url(config.base_url)
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": effective_max_tokens,
        "n": n,
    }
    if config.extra_body:
        payload.update(config.extra_body)
        payload["n"] = n

    body = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None
    refreshed_on_401 = False

    for attempt in range(config.max_retries + 1):
        token = config.api_key_provider() if config.api_key_provider is not None else config.api_key
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        retry_after: str | None = None
        try:
            with urllib.request.urlopen(req, timeout=config.timeout_s) as resp:
                raw_json = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw_json)
            raw_choices = data.get("choices") or []
            if len(raw_choices) != n:
                raise RuntimeError(
                    f"OpenAI response returned {len(raw_choices)} choices for n={n}: "
                    f"{raw_json[:300]}"
                )
            ordered_choices = sorted(
                enumerate(raw_choices),
                key=lambda item: (
                    int(item[1].get("index", item[0]))
                    if isinstance(item[1], dict) and isinstance(item[1].get("index"), int)
                    else item[0]
                ),
            )
            usage = data.get("usage") or {}
            p_tok = usage.get("prompt_tokens")
            prompt_tokens = int(p_tok) if isinstance(p_tok, int) else None
            outputs: list[ChatCompletionOutput] = []
            for _, choice in ordered_choices:
                msg = choice.get("message") if isinstance(choice, dict) else {}
                text = normalize_message_response(msg or {})
                finish_reason = (
                    _normalize_finish_reason(choice.get("finish_reason"))
                    if isinstance(choice, dict)
                    else None
                )
                tok_ids = choice.get("token_ids") if isinstance(choice, dict) else None
                comp_tokens = len(tok_ids) if isinstance(tok_ids, list) else None
                outputs.append(
                    ChatCompletionOutput(
                        raw_response_text=text,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=comp_tokens,
                        finish_reason=finish_reason,
                    )
                )
            return outputs
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if (
                exc.code == 401
                and config.api_key_provider is not None
                and not refreshed_on_401
                and attempt < config.max_retries
            ):
                refreshed_on_401 = True
                invalidate = getattr(config.api_key_provider, "invalidate", None)
                if callable(invalidate):
                    invalidate()
                continue
            if exc.code not in _RETRYABLE_STATUS_CODES or attempt >= config.max_retries:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if attempt >= config.max_retries:
                raise RuntimeError(f"Request failed for {url}: {exc}") from exc

        time.sleep(_retry_delay_seconds(attempt, retry_after))

    raise RuntimeError(f"Exhausted retries for {url}: {last_exc}")


def resolve_effective_max_tokens(
    messages: list[dict[str, str]],
    config: OpenAIChatConfig,
) -> int:
    """Clamp per-request ``max_tokens`` when ``config.max_model_len`` is set."""
    if config.max_model_len is None:
        return config.max_tokens
    if config.prompt_token_counter is not None:
        prompt_toks = int(config.prompt_token_counter(messages))
    else:
        total_chars = sum(len(str(m.get("content") or "")) for m in messages)
        prompt_toks = max(1, (total_chars + 1) // 2 + 128)
    available = config.max_model_len - max(0, prompt_toks) - max(0, config.prompt_token_margin)
    if available <= 0:
        return min(config.max_tokens, 256)
    return min(config.max_tokens, max(min(config.max_tokens, 256), available))


def call_chat_completion(
    messages: list[dict[str, str]],
    config: OpenAIChatConfig,
) -> ChatCompletionOutput:
    """Send a chat completion request with streaming and exponential backoff support."""
    url = resolve_chat_completions_url(config.base_url)
    effective_max_tokens = resolve_effective_max_tokens(messages, config)
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": effective_max_tokens,
    }
    if config.extra_body:
        payload.update(config.extra_body)
    if config.stream:
        payload["stream"] = True
        payload.setdefault("stream_options", {"include_usage": True})

    body = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None
    refreshed_on_401 = False

    for attempt in range(config.max_retries + 1):
        token = config.api_key_provider() if config.api_key_provider is not None else config.api_key
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        retry_after: str | None = None
        try:
            with urllib.request.urlopen(req, timeout=config.timeout_s) as resp:
                if config.stream:
                    return _consume_sse_chat_completion(resp)
                raw_json = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw_json)
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"OpenAI response contained no choices: {raw_json[:300]}")
            choice0 = choices[0]
            msg = choice0.get("message") if isinstance(choice0, dict) else {}
            text = normalize_message_response(msg or {})
            finish_reason = (
                _normalize_finish_reason(choice0.get("finish_reason"))
                if isinstance(choice0, dict)
                else None
            )
            usage = data.get("usage") or {}
            p_tok = usage.get("prompt_tokens")
            c_tok = usage.get("completion_tokens")
            return ChatCompletionOutput(
                raw_response_text=text,
                prompt_tokens=int(p_tok) if isinstance(p_tok, int) else None,
                completion_tokens=int(c_tok) if isinstance(c_tok, int) else None,
                finish_reason=finish_reason,
            )
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if (
                exc.code == 401
                and config.api_key_provider is not None
                and not refreshed_on_401
                and attempt < config.max_retries
            ):
                refreshed_on_401 = True
                invalidate = getattr(config.api_key_provider, "invalidate", None)
                if callable(invalidate):
                    invalidate()
                continue
            if exc.code not in _RETRYABLE_STATUS_CODES or attempt >= config.max_retries:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if attempt >= config.max_retries:
                raise RuntimeError(f"Request failed for {url}: {exc}") from exc

        time.sleep(_retry_delay_seconds(attempt, retry_after))

    raise RuntimeError(f"Exhausted retries for {url}: {last_exc}")
