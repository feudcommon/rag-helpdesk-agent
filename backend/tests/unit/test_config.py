import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_defaults_point_to_local_ollama() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_base_url == "http://localhost:11434/v1"
    assert s.llm_model == "llama3.1:8b"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "other-model")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_model == "other-model"
    assert s.log_level == "DEBUG"


def test_invalid_log_level_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "loud")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_cors_origins_are_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "http://a.com, http://b.com")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.cors_origin_list == ["http://a.com", "http://b.com"]
