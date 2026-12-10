"""OpenAI-compatible endpoint abstraction with open-weight license hygiene enforcement."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse

from scripts.eval_baseline.openai_client import OpenAIChatConfig

# Lowercase substrings/prefixes disallowed to avoid proprietary commercial ToS contamination.
_DISALLOWED_PROPRIETARY_MARKERS: tuple[str, ...] = (
    "openai/",
    "anthropic/",
    "google/gemini",
    "gemini/",
    "gemini-",
    "chatgpt",
    "gpt-3",
    "gpt-4",
    "gpt-5",
    "gpt-6",
    "claude-",
    "claude/",
    "o1-",
    "o3-",
    "o4-",
    "x-ai/grok",
    "grok-",
    "cohere/command-r-plus",
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_open_weight_model(model_name: str) -> None:
    """Reject proprietary commercial models to maintain clean permissive open-weight provenance."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    lower = model_name.strip().lower()
    for marker in _DISALLOWED_PROPRIETARY_MARKERS:
        if lower.startswith(marker) or marker in lower:
            raise ValueError(
                f"Model {model_name!r} appears to be a proprietary commercial model ({marker!r}). "
                "Use permissive open-weight models only (e.g. 'google/gemma-4-31b-it', "
                "'google/gemma-4-E4B-it', 'nvidia/nemotron-3.5-lightning', 'qwen/*', or local GGUF "
                "IDs) to keep public competition data free of license/ToS contamination."
            )


def is_loopback_url(base_url: str) -> bool:
    """Return True when ``base_url`` points to localhost / loopback."""
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def resolve_api_key(base_url: str, api_key_env: str | None = None) -> str:
    """Resolve an API key from ``api_key_env``, allowing unauthenticated loopback servers."""
    if api_key_env:
        val = os.environ.get(api_key_env, "").strip()
        if val:
            return val
        if not is_loopback_url(base_url):
            raise ValueError(
                f"Environment variable '{api_key_env}' is required for non-local endpoint "
                f"{base_url!r}."
            )
    if is_loopback_url(base_url):
        return "EMPTY"
    raise ValueError(
        f"Non-local endpoint {base_url!r} requires --*-api-key-env pointing to a set env var "
        "(e.g. OPENROUTER_API_KEY) or 'gcloud' for Vertex AI OAuth."
    )


def _resolve_gcloud_executable() -> str:
    """Resolve the gcloud CLI binary on Windows or POSIX without picking .ps1 wrappers."""
    for candidate in ("gcloud.cmd", "gcloud.exe", "gcloud"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise RuntimeError("gcloud CLI not found in PATH for Vertex AI OAuth token lookup.")


class GcloudTokenProvider:
    """Thread-safe cached OAuth bearer token provider using ``gcloud auth print-access-token``."""

    def __init__(self, *, ttl_seconds: float = 2700.0) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._token = ""
        self._expires_at = 0.0

    def invalidate(self) -> None:
        """Clear the cached OAuth token so the next call refreshes from gcloud."""
        with self._lock:
            self._token = ""
            self._expires_at = 0.0

    def __call__(self) -> str:
        with self._lock:
            now = time.monotonic()
            if self._token and now < self._expires_at:
                return self._token
            exe = _resolve_gcloud_executable()
            try:
                proc = subprocess.run(
                    [exe, "auth", "print-access-token"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                )
            except subprocess.SubprocessError as exc:
                raise RuntimeError(
                    "gcloud auth print-access-token failed; run 'gcloud auth login' "
                    "or verify active credentials."
                ) from exc
            token = proc.stdout.strip()
            if not token:
                raise RuntimeError("gcloud auth print-access-token returned an empty token.")
            self._token = token
            self._expires_at = now + self._ttl_seconds
            return token


_GCLOUD_LOCK = threading.Lock()
_GCLOUD_TOKEN_PROVIDER: GcloudTokenProvider | None = None


def get_gcloud_token_provider() -> GcloudTokenProvider:
    """Return the process-wide shared ``GcloudTokenProvider`` instance."""
    global _GCLOUD_TOKEN_PROVIDER
    with _GCLOUD_LOCK:
        if _GCLOUD_TOKEN_PROVIDER is None:
            _GCLOUD_TOKEN_PROVIDER = GcloudTokenProvider()
        return _GCLOUD_TOKEN_PROVIDER


@dataclass(frozen=True)
class EndpointSpec:
    """Configuration for a local llama.cpp/vLLM or remote OpenRouter/Vertex MaaS endpoint."""

    base_url: str
    model: str
    api_key_env: str | None = None
    temperature: float = 0.7
    top_p: float | None = 0.95
    top_k: int | None = 64
    max_tokens: int = 8192
    timeout_s: float = 300.0
    max_retries: int = 3
    reasoning_effort: str | None = None
    skip_special_tokens: bool | None = None
    enable_thinking: bool | None = None
    stream: bool = False

    def __post_init__(self) -> None:
        if not self.base_url or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        validate_open_weight_model(self.model)
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {self.timeout_s}")

    def to_openai_config(self) -> OpenAIChatConfig:
        """Build an ``OpenAIChatConfig`` with validated model & environment/gcloud auth."""
        extra_body: dict[str, object] = {}
        if self.top_p is not None:
            extra_body["top_p"] = self.top_p
        if self.top_k is not None and self.top_k > 0:
            extra_body["top_k"] = self.top_k
        if self.reasoning_effort and self.reasoning_effort.strip():
            extra_body["reasoning_effort"] = self.reasoning_effort.strip()
        if self.skip_special_tokens is not None:
            extra_body["skip_special_tokens"] = bool(self.skip_special_tokens)
        if self.enable_thinking is not None:
            extra_body["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}

        env_name = (self.api_key_env or "").strip()
        if env_name.lower() == "gcloud":
            api_key = ""
            api_key_provider = get_gcloud_token_provider()
        else:
            api_key = resolve_api_key(self.base_url, self.api_key_env)
            api_key_provider = None

        return OpenAIChatConfig(
            base_url=self.base_url,
            model=self.model,
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            extra_body=extra_body or None,
            stream=self.stream,
            api_key_provider=api_key_provider,
        )


def add_endpoint_cli_args(
    parser: argparse.ArgumentParser,
    role: str,
    *,
    default_base_url: str,
    default_model: str,
    default_api_key_env: str | None,
    default_temperature: float,
    default_top_p: float = 0.95,
    default_top_k: int = 64,
    default_max_tokens: int = 8192,
    default_timeout: float = 300.0,
    default_reasoning_effort: str | None = None,
    default_stream: bool = False,
) -> None:
    """Register ``--<role>-*`` CLI flags for local or OpenRouter/Vertex/vLLM endpoints."""
    prefix = f"--{role}"
    parser.add_argument(
        f"{prefix}-base-url",
        default=default_base_url,
        help=f"OpenAI-compatible base URL for {role} (default: {default_base_url}).",
    )
    parser.add_argument(
        f"{prefix}-model",
        default=default_model,
        help=f"Open-weight model ID for {role} (default: {default_model}).",
    )
    parser.add_argument(
        f"{prefix}-api-key-env",
        default=default_api_key_env,
        help=(
            f"Env var name holding {role} API key, or 'gcloud' for Vertex AI OAuth auto-refresh "
            f"(default: {default_api_key_env or 'none'}; loopback defaults to EMPTY)."
        ),
    )
    parser.add_argument(
        f"{prefix}-temperature",
        type=float,
        default=default_temperature,
        help=f"Sampling temperature for {role} (default: {default_temperature}).",
    )
    parser.add_argument(
        f"{prefix}-top-p",
        type=float,
        default=default_top_p,
        help=f"Top-p nucleus cutoff for {role} (default: {default_top_p}).",
    )
    parser.add_argument(
        f"{prefix}-top-k",
        type=int,
        default=default_top_k,
        help=(
            f"Top-k cutoff for {role} (<= 0 omits top_k; default: {default_top_k})."
        ),
    )
    parser.add_argument(
        f"{prefix}-max-tokens",
        type=int,
        default=default_max_tokens,
        help=f"Max completion tokens for {role} (default: {default_max_tokens}).",
    )
    parser.add_argument(
        f"{prefix}-timeout",
        type=float,
        default=default_timeout,
        help=f"Per-request timeout in seconds for {role} (default: {default_timeout}).",
    )
    parser.add_argument(
        f"{prefix}-reasoning-effort",
        choices=("low", "medium", "high"),
        default=default_reasoning_effort,
        help=f"Optional reasoning_effort hint for {role} (default: omitted).",
    )
    parser.add_argument(
        f"{prefix}-skip-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            f"Optional vLLM skip_special_tokens override for {role} "
            "(pass --no-*-skip-special-tokens to preserve <|channel>thought...<channel|>)."
        ),
    )
    parser.add_argument(
        f"{prefix}-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            f"Optional chat_template_kwargs.enable_thinking override for {role} "
            "(pass --*-enable-thinking for Gemma-4 Thinking-ON on vLLM)."
        ),
    )
    parser.add_argument(
        f"{prefix}-stream",
        action=argparse.BooleanOptionalAction,
        default=default_stream,
        help=f"Use SSE streaming for {role} chat completions (default: {default_stream}).",
    )


def endpoint_spec_from_args(args: argparse.Namespace, role: str) -> EndpointSpec:
    """Construct a validated ``EndpointSpec`` from parsed ``--<role>-*`` CLI args."""
    raw_top_k = getattr(args, f"{role}_top_k")
    top_k = int(raw_top_k) if (raw_top_k is not None and int(raw_top_k) > 0) else None
    return EndpointSpec(
        base_url=getattr(args, f"{role}_base_url"),
        model=getattr(args, f"{role}_model"),
        api_key_env=getattr(args, f"{role}_api_key_env"),
        temperature=getattr(args, f"{role}_temperature"),
        top_p=getattr(args, f"{role}_top_p"),
        top_k=top_k,
        max_tokens=getattr(args, f"{role}_max_tokens"),
        timeout_s=getattr(args, f"{role}_timeout"),
        reasoning_effort=getattr(args, f"{role}_reasoning_effort"),
        skip_special_tokens=getattr(args, f"{role}_skip_special_tokens", None),
        enable_thinking=getattr(args, f"{role}_enable_thinking", None),
        stream=bool(getattr(args, f"{role}_stream")),
    )
