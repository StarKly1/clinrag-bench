from pathlib import Path

import pytest
from pydantic import ValidationError

from clinrag_bench import Settings, __version__


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings()
    assert __version__ == "0.1.0"
    assert settings.embedding_dim == 768
    assert settings.abstention_threshold == pytest.approx(0.55)
    assert settings.gemini_api_key is None


def test_require_gemini_api_key_missing_and_whitespace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Settings().require_gemini_api_key()

    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Settings().require_gemini_api_key()


def test_gemini_api_key_redacted_in_repr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-key")
    settings = Settings()
    assert settings.require_gemini_api_key() == "test-secret-key"
    assert "test-secret-key" not in repr(settings)


def test_settings_validation_bounds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ABSTENTION_THRESHOLD", "1.5")
    with pytest.raises(ValidationError):
        Settings()

    monkeypatch.delenv("ABSTENTION_THRESHOLD", raising=False)
    monkeypatch.setenv("EMBEDDING_DIM", "0")
    with pytest.raises(ValidationError):
        Settings()
