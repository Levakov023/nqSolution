"""Loopback TCP tests for GeminiExtractor retries, header auth, and disk caching."""

from __future__ import annotations

import json
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.extractor import DiskCachedExtractor, GeminiExtractor
from src.schemas import Category, Claim


def _sample_gemini_body() -> dict[str, Any]:
    extracted = {
        "vendor_name": "Test Cafe",
        "document_number": "100/2026",
        "document_date": "2026-12-10",
        "currency": "EUR",
        "total_amount": 18.00,
        "is_credit_note": False,
        "line_items": [
            {
                "description": "Pasta",
                "category": "meal",
                "amount": 18.00,
                "contains_alcohol": False,
                "is_personal": False,
                "accommodation_nights": None,
                "transport_kind": None,
            }
        ],
        "is_client_meal": False,
        "client_name": None,
        "business_purpose_status": "clear",
        "anomaly_note": None,
        "is_unreadable": False,
    }
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps(extracted)}],
                }
            }
        ]
    }


def test_retry_header_auth_and_disk_cache_over_loopback(tmp_path: Path) -> None:
    observed_requests: list[tuple[str, str | None]] = []
    status_sequence = [429, 503, 200]
    body_bytes = json.dumps(_sample_gemini_body()).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(content_len)
            observed_requests.append((self.path, self.headers.get("x-goog-api-key")))
            idx = min(len(observed_requests) - 1, len(status_sequence) - 1)
            status = status_sequence[idx]

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if status in {429, 503}:
                self.send_header("Retry-After", "0")
                payload = b'{"error": "temporary"}'
            else:
                payload = body_bytes
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        claim = Claim(
            id="99",
            employee="Ana",
            submitted_date="2026-12-10",
            amount_eur=Decimal("18.00"),
            description="Lunch",
            document="lunch.pdf",
        )
        pdf_bytes = b"%PDF-1.4 dummy"
        inner = GeminiExtractor(
            api_key="test-header-key-value",
            base_url=f"http://127.0.0.1:{port}",
            min_interval_seconds=0.0,
            base_backoff_seconds=0.01,
            max_retries=3,
        )
        cached = DiskCachedExtractor(inner, tmp_path / "cache")

        try:
            first = cached.extract(claim, pdf_bytes)
            second = cached.extract(claim, pdf_bytes)
        finally:
            inner.close()
    finally:
        server.shutdown()
        server.server_close()

    assert len(observed_requests) == 3
    for path, header_val in observed_requests:
        assert "key=" not in path
        assert header_val == "test-header-key-value"

    assert first.vendor_name == "Test Cafe"
    assert first.total_amount == Decimal("18.00")
    assert first.line_items[0].category == Category.MEAL
    assert second == first
