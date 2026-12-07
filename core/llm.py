"""Groq inference shared by every page.

The prompt is the main page's original prompt, unchanged; prompt redesign belongs
to the detection-quality phase. Errors are converted to ``AnalysisError`` whose
``user_message`` is safe to show in the UI (no secrets, no raw API bodies).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import groq
from groq import Groq

from core.config import Settings, get_settings
from core.validation import InvalidAnalysisError, normalize_analysis, parse_model_json

logger = logging.getLogger("news_detector.llm")

DEFAULT_CATEGORY_SCOPE = "All-Detect"

# Attempts when the model produces unusable output (invalid JSON, empty answer).
# Network-level retries are handled separately by the Groq client (max_retries).
INVALID_OUTPUT_ATTEMPTS = 2

_PROMPT_TEMPLATE = """Analyze the provided news content under the category context: '{category_scope}'.
    Return a structural JSON string containing these parameters exactly. Do not wrap output inside markdown blocks.

    JSON Format Schema:
    {{
      "category": "Topic Category Name",
      "authenticity_score": 80,
      "bias_score": 20,
      "verdict": "Credible" or "Questionable" or "Fake",
      "headline_status": "Provide an in-depth breakdown explaining why this headline claim is wrong, accurate, or deceptive.",
      "key_findings": ["Analytical insight item 1", "Analytical insight item 2"],
      "red_flags": ["Anomaly flag 1"]
    }}"""

_MODEL_UNAVAILABLE_HINTS = (
    "decommission", "deprecat", "does not exist", "not found", "no longer",
    "model_not_found", "not supported", "unknown model",
)


class AnalysisError(Exception):
    """An analysis failure with a message that is safe to show to users."""

    def __init__(self, user_message: str, *, kind: str = "unknown") -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.kind = kind


def build_prompt(category_scope: str) -> str:
    return _PROMPT_TEMPLATE.format(category_scope=category_scope or DEFAULT_CATEGORY_SCOPE)


def _error_details(exc: Exception) -> tuple[str, str]:
    """Return (code, message) from a Groq API error body, lowercased."""
    body: Any = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    code = message = ""
    if isinstance(body, dict):
        code = str(body.get("code") or body.get("type") or "")
        message = str(body.get("message") or "")
    if not message:
        message = str(getattr(exc, "message", "") or "")
    return code.lower(), message.lower()


def _retry_after_seconds(exc: Exception) -> Optional[int]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        return max(1, int(float(headers.get("retry-after", ""))))
    except (TypeError, ValueError):
        return None


def map_api_error(exc: Exception, settings: Settings) -> AnalysisError:
    """Translate a Groq SDK exception into a user-safe AnalysisError."""
    code, message = _error_details(exc)
    status = getattr(exc, "status_code", None)
    logger.warning(
        "Groq request failed: %s status=%s code=%s", type(exc).__name__, status, code or "-"
    )

    if isinstance(exc, groq.APITimeoutError):
        return AnalysisError(
            "The AI service took too long to respond. Please try again in a moment.",
            kind="timeout",
        )
    if isinstance(exc, groq.APIConnectionError):
        return AnalysisError(
            "Could not reach the AI service. Check your internet connection and try again.",
            kind="connection",
        )
    if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return AnalysisError(
            "The AI service rejected the configured API key. Check that GROQ_API_KEY "
            "is set correctly in your .env file or Streamlit secrets.",
            kind="auth",
        )
    if isinstance(exc, groq.RateLimitError):
        wait = _retry_after_seconds(exc)
        hint = f" Please wait about {wait} seconds and try again." if wait else (
            " Please wait a minute and try again."
        )
        return AnalysisError(
            "The AI service is receiving too many requests right now." + hint,
            kind="rate_limit",
        )
    model_problem = "model" in message or code.startswith("model")
    if isinstance(exc, groq.NotFoundError) or (
        isinstance(exc, groq.BadRequestError)
        and model_problem
        and any(hint in f"{code} {message}" for hint in _MODEL_UNAVAILABLE_HINTS)
    ):
        return AnalysisError(
            f"The configured AI model ('{settings.model}') is not available; it may have "
            "been retired. Set GROQ_MODEL to a model listed at "
            "https://console.groq.com/docs/models.",
            kind="model_unavailable",
        )
    if isinstance(exc, groq.BadRequestError) and "json" in f"{code} {message}":
        return AnalysisError(
            "The AI returned an incomplete answer. Please try again.",
            kind="invalid_output",
        )
    if status == 413 or "context_length" in code or "too long" in message:
        return AnalysisError(
            "This text is too long for the AI service. Try a shorter excerpt.",
            kind="too_long",
        )
    if isinstance(exc, groq.InternalServerError) or (status is not None and status >= 498):
        return AnalysisError(
            "The AI service is temporarily unavailable. Please try again shortly.",
            kind="service_unavailable",
        )
    if isinstance(exc, groq.APIStatusError):
        return AnalysisError(
            f"The AI service returned an unexpected error (HTTP {status}). Please try again.",
            kind="api_error",
        )
    return AnalysisError(
        "The AI service returned an unexpected error. Please try again.", kind="api_error"
    )


def create_client(settings: Settings) -> Groq:
    return Groq(
        api_key=settings.groq_api_key,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
    )


def _request_kwargs(text: str, category_scope: str, settings: Settings) -> dict:
    kwargs: dict = {
        "model": settings.model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": build_prompt(category_scope)},
            {"role": "user", "content": text[: settings.max_input_chars]},
        ],
        "temperature": settings.temperature,
        "max_completion_tokens": settings.max_completion_tokens,
    }
    if settings.sends_reasoning_effort:
        kwargs["reasoning_effort"] = settings.reasoning_effort
        # The app never shows the reasoning text, so don't transfer it.
        kwargs["include_reasoning"] = False
    return kwargs


def _single_attempt(client: Any, kwargs: dict) -> dict:
    completion = client.chat.completions.create(**kwargs)
    choice = completion.choices[0] if getattr(completion, "choices", None) else None
    content = getattr(getattr(choice, "message", None), "content", None)
    if not content or not str(content).strip():
        if getattr(choice, "finish_reason", None) == "length":
            raise AnalysisError(
                "The AI ran out of room before finishing its answer. Please try again "
                "with a shorter text.",
                kind="truncated",
            )
        raise AnalysisError("The AI returned an empty answer. Please try again.",
                            kind="invalid_output")
    try:
        return normalize_analysis(parse_model_json(content))
    except InvalidAnalysisError as exc:
        logger.warning("Model output failed validation: %s", exc)
        raise AnalysisError(
            "The AI's answer could not be read. Please try again.", kind="invalid_output"
        ) from exc


def analyze_content(
    text: str,
    category_scope: str = DEFAULT_CATEGORY_SCOPE,
    *,
    settings: Optional[Settings] = None,
    client: Any = None,
) -> dict:
    """Analyze text with the configured Groq model and return validated metrics.

    Raises AnalysisError with a user-safe message on any failure.
    """
    settings = settings or get_settings()
    if not text or not text.strip():
        raise AnalysisError("There is no text to analyze.", kind="empty_input")
    if not settings.has_api_key:
        raise AnalysisError(
            "The AI service is not configured: GROQ_API_KEY is missing. Add it to your "
            ".env file or Streamlit secrets.",
            kind="missing_key",
        )

    kwargs = _request_kwargs(text.strip(), category_scope, settings)
    owns_client = client is None
    if owns_client:
        client = create_client(settings)
    try:
        last_error: Optional[AnalysisError] = None
        for _ in range(INVALID_OUTPUT_ATTEMPTS):
            try:
                return _single_attempt(client, kwargs)
            except AnalysisError as exc:
                if exc.kind != "invalid_output":
                    raise
                last_error = exc
            except groq.GroqError as exc:
                mapped = map_api_error(exc, settings)
                if mapped.kind != "invalid_output":
                    raise mapped from exc
                last_error = mapped
        raise last_error or AnalysisError(
            "The AI's answer could not be read. Please try again.", kind="invalid_output"
        )
    finally:
        if owns_client:
            client.close()
