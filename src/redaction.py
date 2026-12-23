"""Process-wide log redaction for API keys and email addresses."""

from __future__ import annotations

import logging
import re
from typing import Any

_GOOGLE_API_KEY_RE = re.compile(r"(?:AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_.]{20,})")
_KEY_ASSIGNMENT_RE = re.compile(
    r"(?i)(gemini_api_key|google_api_key|x-goog-api-key)(\s*[:=]\s*)([^\s,;\"']+)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

_FACTORY_MARKER = "_nqode_redacting_factory"


def redact_sensitive_text(text: str) -> str:
    """Scrub API keys, secret header assignments, and email addresses."""
    scrubbed = _KEY_ASSIGNMENT_RE.sub(r"\1\2[REDACTED]", text)
    scrubbed = _GOOGLE_API_KEY_RE.sub("[REDACTED_API_KEY]", scrubbed)
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
    return scrubbed


def install_log_redaction() -> None:
    """Idempotently wrap logging.setLogRecordFactory for all loggers."""
    current_factory = logging.getLogRecordFactory()
    if getattr(current_factory, _FACTORY_MARKER, False):
        return

    def _redacting_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = current_factory(*args, **kwargs)
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        scrubbed = redact_sensitive_text(rendered)
        if scrubbed != rendered or record.args:
            record.msg = scrubbed
            record.args = ()
        return record

    setattr(_redacting_factory, _FACTORY_MARKER, True)
    logging.setLogRecordFactory(_redacting_factory)
