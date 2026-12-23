"""Tests for idempotent process-wide log redaction including child loggers."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.cli import _resolve_setting
from src.redaction import install_log_redaction


def test_child_logger_redacts_secrets_and_emails(caplog: pytest.LogCaptureFixture) -> None:
    install_log_redaction()
    install_log_redaction()  # verify idempotency

    child_logger = logging.getLogger("nqode.child.redaction_test")
    fake_aiza_key = "AIzaSyDummySecretKey123456789012345"
    fake_aq_key = "AQ.Ab8RN6DummySecretKeyValue1234567890"
    fake_email = "test.user@example.com"

    with caplog.at_level(logging.INFO):
        child_logger.info("Sending key=%s for %s", fake_aiza_key, fake_email)
        child_logger.info("Using token %s", fake_aq_key)
        child_logger.info("Header x-goog-api-key: another-secret-token")

    assert fake_aiza_key not in caplog.text
    assert fake_aq_key not in caplog.text
    assert fake_email not in caplog.text
    assert "another-secret-token" not in caplog.text
    assert caplog.text.count("[REDACTED_API_KEY]") == 2
    assert "[REDACTED_EMAIL]" in caplog.text


def test_resolve_setting_handles_utf8_bom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_bytes(b"\xef\xbb\xbfGEMINI_API_KEY=dummy_val\n")
    assert _resolve_setting("GEMINI_API_KEY", env_file) == "dummy_val"
