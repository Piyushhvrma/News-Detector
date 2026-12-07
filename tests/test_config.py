from pathlib import Path

from core.config import DEFAULT_MODEL, Settings, load_settings
from tests.conftest import FAKE_KEY, ROOT


def test_defaults_without_any_configuration():
    s = load_settings(env={}, secrets={})
    assert s.model == DEFAULT_MODEL == "openai/gpt-oss-120b"
    assert not s.has_api_key
    assert s.request_timeout == 30.0 and s.max_retries == 1
    assert s.reasoning_effort == "low" and s.sends_reasoning_effort


def test_environment_values_are_used():
    s = load_settings(env={"GROQ_API_KEY": FAKE_KEY, "GROQ_MODEL": "qwen/qwen3.6-27b",
                           "GROQ_TIMEOUT_SECONDS": "12.5", "GROQ_MAX_RETRIES": "0"},
                      secrets={})
    assert s.groq_api_key == FAKE_KEY and s.model == "qwen/qwen3.6-27b"
    assert s.request_timeout == 12.5 and s.max_retries == 0
    # reasoning_effort is only sent to gpt-oss models
    assert not s.sends_reasoning_effort


def test_streamlit_secrets_are_a_fallback_and_env_wins():
    from_secrets = load_settings(env={}, secrets={"GROQ_API_KEY": FAKE_KEY})
    assert from_secrets.groq_api_key == FAKE_KEY
    both = load_settings(env={"GROQ_MODEL": "env-model"}, secrets={"GROQ_MODEL": "secret-model"})
    assert both.model == "env-model"
    blank_env = load_settings(env={"GROQ_MODEL": "  "}, secrets={"GROQ_MODEL": "secret-model"})
    assert blank_env.model == "secret-model"


def test_invalid_numbers_fall_back_to_defaults():
    s = load_settings(env={"GROQ_TIMEOUT_SECONDS": "abc", "GROQ_MAX_RETRIES": "99",
                           "MAX_INPUT_CHARS": "-5", "GROQ_REASONING_EFFORT": "extreme"},
                      secrets={})
    assert s.request_timeout == 30.0 and s.max_retries == 1
    assert s.max_input_chars == 5000 and s.reasoning_effort == "low"


def test_reasoning_effort_can_be_disabled():
    s = load_settings(env={"GROQ_REASONING_EFFORT": "none"}, secrets={})
    assert s.reasoning_effort is None and not s.sends_reasoning_effort


def test_api_key_is_not_in_repr():
    s = Settings(groq_api_key=FAKE_KEY)
    assert FAKE_KEY not in repr(s) and FAKE_KEY not in str(s)


def test_default_load_reads_environment(clean_env):
    clean_env.setenv("GROQ_API_KEY", FAKE_KEY)
    s = load_settings()
    assert s.has_api_key and s.model == DEFAULT_MODEL


def test_pages_do_not_hardcode_a_model_id():
    for path in [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py"))]:
        source = Path(path).read_text(encoding="utf-8")
        for needle in ("llama-3", "gpt-oss", "Groq(", "chat.completions"):
            assert needle not in source, f"{path.name} contains {needle!r}"
