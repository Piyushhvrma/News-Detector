"""Central configuration for every page.

Lookup order for each setting:
    1. Environment variable (a local ``.env`` file is loaded into the environment).
    2. Streamlit secrets (``.streamlit/secrets.toml`` locally, or the Secrets panel
       on Streamlit Community Cloud).
    3. The default defined here.

Secret values are never logged and are excluded from ``repr(Settings)``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from dotenv import load_dotenv

logger = logging.getLogger("news_detector.config")

# Groq retired llama-3.3-70b-versatile on 2026-08-16 and recommends
# openai/gpt-oss-120b as its replacement (https://console.groq.com/docs/deprecations).
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 1
DEFAULT_TEMPERATURE = 0.1
# gpt-oss models spend completion tokens on reasoning before the JSON answer, so the
# budget must leave room for both. Groq's default (1024) can be too low.
DEFAULT_MAX_COMPLETION_TOKENS = 3072
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_INPUT_CHARS = 5000

# How long a successfully extracted article is reused for the same URL.
EXTRACTION_CACHE_TTL_SECONDS = 30 * 60

# Abuse limits (in-memory, per server process; 0 disables a limit). See core/ratelimit.py.
DEFAULT_SESSION_ANALYSES_PER_MINUTE = 6
DEFAULT_SESSION_SEARCHES_PER_MINUTE = 10
DEFAULT_GLOBAL_ANALYSES_PER_MINUTE = 60
DEFAULT_GLOBAL_SEARCHES_PER_MINUTE = 30
# How long an identical analysis request reuses the previous result (0 disables).
DEFAULT_ANALYSIS_CACHE_TTL_SECONDS = 30 * 60
# Longest pasted text accepted (only the first MAX_INPUT_CHARS are sent to the model).
MAX_PASTED_CHARS = 100_000

_REASONING_EFFORTS = ("low", "medium", "high")
# Groq documents reasoning_effort for these models only.
_REASONING_EFFORT_MODEL_PREFIXES = ("openai/gpt-oss",)


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    temperature: float = DEFAULT_TEMPERATURE
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
    session_analyses_per_minute: int = DEFAULT_SESSION_ANALYSES_PER_MINUTE
    session_searches_per_minute: int = DEFAULT_SESSION_SEARCHES_PER_MINUTE
    global_analyses_per_minute: int = DEFAULT_GLOBAL_ANALYSES_PER_MINUTE
    global_searches_per_minute: int = DEFAULT_GLOBAL_SEARCHES_PER_MINUTE
    analysis_cache_ttl: int = DEFAULT_ANALYSIS_CACHE_TTL_SECONDS

    @property
    def has_api_key(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def sends_reasoning_effort(self) -> bool:
        return bool(self.reasoning_effort) and self.model.startswith(
            _REASONING_EFFORT_MODEL_PREFIXES
        )


def _streamlit_secrets() -> Mapping[str, Any]:
    """Return Streamlit secrets if a secrets file exists, otherwise an empty mapping.

    Uses ``load_if_toml_exists`` so a missing file never prints an error into the page.
    """
    try:
        import streamlit as st

        if st.secrets.load_if_toml_exists():
            return st.secrets
    except Exception:  # e.g. a malformed secrets.toml
        logger.warning(
            "Streamlit secrets could not be read; using environment variables only."
        )
    return {}


def _lookup(name: str, env: Mapping[str, str], secrets: Mapping[str, Any]) -> Optional[str]:
    value: Any = env.get(name)
    if value is None or not str(value).strip():
        try:
            value = secrets.get(name)
        except Exception:
            value = None
    if value is None or isinstance(value, Mapping):
        return None
    text = str(value).strip()
    return text or None


def _parse_number(name: str, raw: Optional[str], default, cast, minimum, maximum):
    if raw is None:
        return default
    try:
        value = cast(raw)
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid value for %s; using the default.", name)
        return default
    if value < minimum or value > maximum:
        logger.warning("%s is outside %s-%s; using the default.", name, minimum, maximum)
        return default
    return value


def _parse_reasoning_effort(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return DEFAULT_REASONING_EFFORT
    value = raw.strip().lower()
    if value in ("", "none", "off", "disabled"):
        return None
    if value not in _REASONING_EFFORTS:
        logger.warning("Ignoring invalid GROQ_REASONING_EFFORT; using the default.")
        return DEFAULT_REASONING_EFFORT
    return value


def load_settings(
    env: Optional[Mapping[str, str]] = None,
    secrets: Optional[Mapping[str, Any]] = None,
) -> Settings:
    """Build Settings from the environment and Streamlit secrets.

    ``env`` and ``secrets`` can be injected for tests.
    """
    if env is None:
        load_dotenv(override=False)
        env = os.environ
    if secrets is None:
        secrets = _streamlit_secrets()

    def get(name: str) -> Optional[str]:
        return _lookup(name, env, secrets)

    return Settings(
        groq_api_key=get("GROQ_API_KEY") or "",
        model=get("GROQ_MODEL") or DEFAULT_MODEL,
        request_timeout=_parse_number(
            "GROQ_TIMEOUT_SECONDS", get("GROQ_TIMEOUT_SECONDS"),
            DEFAULT_REQUEST_TIMEOUT_SECONDS, float, 1.0, 300.0,
        ),
        max_retries=_parse_number(
            "GROQ_MAX_RETRIES", get("GROQ_MAX_RETRIES"), DEFAULT_MAX_RETRIES, int, 0, 5,
        ),
        temperature=_parse_number(
            "GROQ_TEMPERATURE", get("GROQ_TEMPERATURE"), DEFAULT_TEMPERATURE, float, 0.0, 2.0,
        ),
        max_completion_tokens=_parse_number(
            "GROQ_MAX_COMPLETION_TOKENS", get("GROQ_MAX_COMPLETION_TOKENS"),
            DEFAULT_MAX_COMPLETION_TOKENS, int, 256, 65536,
        ),
        reasoning_effort=_parse_reasoning_effort(get("GROQ_REASONING_EFFORT")),
        max_input_chars=_parse_number(
            "MAX_INPUT_CHARS", get("MAX_INPUT_CHARS"), DEFAULT_MAX_INPUT_CHARS, int, 200, 50000,
        ),
        session_analyses_per_minute=_parse_number(
            "SESSION_ANALYSES_PER_MINUTE", get("SESSION_ANALYSES_PER_MINUTE"),
            DEFAULT_SESSION_ANALYSES_PER_MINUTE, int, 0, 1000,
        ),
        session_searches_per_minute=_parse_number(
            "SESSION_SEARCHES_PER_MINUTE", get("SESSION_SEARCHES_PER_MINUTE"),
            DEFAULT_SESSION_SEARCHES_PER_MINUTE, int, 0, 1000,
        ),
        global_analyses_per_minute=_parse_number(
            "GLOBAL_ANALYSES_PER_MINUTE", get("GLOBAL_ANALYSES_PER_MINUTE"),
            DEFAULT_GLOBAL_ANALYSES_PER_MINUTE, int, 0, 100000,
        ),
        global_searches_per_minute=_parse_number(
            "GLOBAL_SEARCHES_PER_MINUTE", get("GLOBAL_SEARCHES_PER_MINUTE"),
            DEFAULT_GLOBAL_SEARCHES_PER_MINUTE, int, 0, 100000,
        ),
        analysis_cache_ttl=_parse_number(
            "ANALYSIS_CACHE_TTL_SECONDS", get("ANALYSIS_CACHE_TTL_SECONDS"),
            DEFAULT_ANALYSIS_CACHE_TTL_SECONDS, int, 0, 86400,
        ),
    )


def get_settings() -> Settings:
    """Settings for the current run. Cheap enough to call on every Streamlit rerun."""
    return load_settings()
