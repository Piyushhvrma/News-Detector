import groq
import httpx
import pytest

from core.config import Settings
from core.llm import AnalysisError, analyze_content, create_client, map_api_error
from tests.conftest import FAKE_KEY, VALID_ANALYSIS, completion

SETTINGS = Settings(groq_api_key=FAKE_KEY)
REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def api_error(cls, status, body, headers=None):
    response = httpx.Response(status, request=REQUEST, json=body, headers=headers or {})
    return cls(f"Error code: {status}", response=response, body=body)


def test_request_uses_central_configuration(fake_groq):
    result = analyze_content("Some news text", "Sports", settings=SETTINGS)
    assert result["verdict"] == "Credible" and result["authenticity_score"] == 72

    (call,) = fake_groq.calls
    assert call["model"] == "openai/gpt-oss-120b"
    assert call["response_format"] == {"type": "json_object"}
    assert call["reasoning_effort"] == "low" and call["include_reasoning"] is False
    assert call["max_completion_tokens"] == 3072 and call["temperature"] == 0.1
    assert "'Sports'" in call["messages"][0]["content"]
    assert "JSON" in call["messages"][0]["content"]  # required by Groq JSON mode
    (init,) = fake_groq.init_kwargs
    assert init == {"api_key": FAKE_KEY, "timeout": 30.0, "max_retries": 1}


def untrusted_payload(call) -> str:
    """The analyzed text, without the random boundary lines around it."""
    lines = call["messages"][1]["content"].split("\n")
    assert lines[0].startswith("<<<CONTENT ") and lines[-1].startswith("<<<END CONTENT ")
    return "\n".join(lines[1:-1])


def test_input_is_truncated_to_configured_length(fake_groq):
    analyze_content("x" * 9000, settings=Settings(groq_api_key=FAKE_KEY, max_input_chars=500))
    assert untrusted_payload(fake_groq.calls[0]) == "x" * 500


def test_reasoning_effort_not_sent_to_other_models(fake_groq):
    analyze_content("text", settings=Settings(groq_api_key=FAKE_KEY, model="qwen/qwen3.6-27b"))
    assert "reasoning_effort" not in fake_groq.calls[0]
    assert "include_reasoning" not in fake_groq.calls[0]


def test_missing_key_fails_before_any_request(fake_groq):
    with pytest.raises(AnalysisError) as info:
        analyze_content("text", settings=Settings(groq_api_key=""))
    assert info.value.kind == "missing_key" and fake_groq.calls == []


def test_empty_text_is_rejected(fake_groq):
    with pytest.raises(AnalysisError) as info:
        analyze_content("   ", settings=SETTINGS)
    assert info.value.kind == "empty_input" and fake_groq.calls == []


def test_malformed_json_is_retried_once_then_succeeds(fake_groq):
    fake_groq.responses = ["this is not json", VALID_ANALYSIS]
    assert analyze_content("text", settings=SETTINGS)["verdict"] == "Credible"
    assert len(fake_groq.calls) == 2


def test_persistently_malformed_output_gives_friendly_error(fake_groq):
    fake_groq.responses = ["nope", '{"unrelated": true}']
    with pytest.raises(AnalysisError) as info:
        analyze_content("text", settings=SETTINGS)
    assert info.value.kind == "invalid_output" and len(fake_groq.calls) == 2


def test_partially_invalid_fields_are_repaired(fake_groq):
    fake_groq.responses = ['{"verdict": "MOSTLY FALSE", "authenticity_score": "15%", '
                           '"bias_score": null, "key_findings": "one"}']
    result = analyze_content("text", settings=SETTINGS)
    assert result["verdict"] == "Fake" and result["authenticity_score"] == 15
    assert result["bias_score"] is None and result["key_findings"] == ["one"]


def test_truncated_empty_answer(fake_groq):
    fake_groq.responses = [completion(None, finish_reason="length")]
    with pytest.raises(AnalysisError) as info:
        analyze_content("text", settings=SETTINGS)
    assert info.value.kind == "truncated" and len(fake_groq.calls) == 1


def test_groq_json_validation_error_is_retried(fake_groq):
    bad = api_error(groq.BadRequestError, 400, {"error": {
        "message": "Failed to generate JSON", "code": "json_validate_failed"}})
    fake_groq.responses = [bad, VALID_ANALYSIS]
    assert analyze_content("text", settings=SETTINGS)["verdict"] == "Credible"


@pytest.mark.parametrize("exc, kind", [
    (api_error(groq.AuthenticationError, 401, {"error": {"message": "Invalid API Key"}}), "auth"),
    (api_error(groq.PermissionDeniedError, 403, {"error": {"message": "forbidden"}}), "auth"),
    (api_error(groq.RateLimitError, 429, {"error": {"message": "Rate limit reached"}}), "rate_limit"),
    (api_error(groq.BadRequestError, 400, {"error": {
        "message": "The model `llama-3.3-70b-versatile` has been decommissioned and is no "
                   "longer supported.", "code": "model_decommissioned"}}), "model_unavailable"),
    (api_error(groq.NotFoundError, 404, {"error": {
        "message": "The model `x` does not exist", "code": "model_not_found"}}), "model_unavailable"),
    (api_error(groq.InternalServerError, 503, {"error": {"message": "overloaded"}}), "service_unavailable"),
    (api_error(groq.APIStatusError, 413, {"error": {"message": "too large"}}), "too_long"),
    (api_error(groq.BadRequestError, 400, {"error": {"message": "something odd"}}), "api_error"),
    (groq.APITimeoutError(request=REQUEST), "timeout"),
    (groq.APIConnectionError(request=REQUEST), "connection"),
])
def test_api_errors_are_mapped(fake_groq, exc, kind):
    fake_groq.responses = [exc]
    with pytest.raises(AnalysisError) as info:
        analyze_content("text", settings=SETTINGS)
    assert info.value.kind == kind
    assert len(fake_groq.calls) == 1  # no app-level retry for these
    assert FAKE_KEY not in info.value.user_message
    assert "{" not in info.value.user_message  # raw API bodies are never shown


def test_rate_limit_message_uses_retry_after():
    exc = api_error(groq.RateLimitError, 429, {"error": {"message": "slow down"}},
                    headers={"retry-after": "17"})
    assert "17 seconds" in map_api_error(exc, SETTINGS).user_message


def test_model_unavailable_message_names_setting():
    exc = api_error(groq.NotFoundError, 404, {"error": {"message": "no such model"}})
    message = map_api_error(exc, SETTINGS).user_message
    assert "GROQ_MODEL" in message and "openai/gpt-oss-120b" in message


def test_real_client_is_configured_without_network():
    client = create_client(Settings(groq_api_key=FAKE_KEY, request_timeout=12.0, max_retries=0))
    try:
        assert client.max_retries == 0 and client.timeout == 12.0
    finally:
        client.close()
