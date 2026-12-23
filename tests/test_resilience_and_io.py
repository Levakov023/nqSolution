"""Loopback TCP tests for atomic cache recovery, failure isolation, circuit breaker, and audit log."""

from __future__ import annotations

import csv
import json
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from src.cli import run_pipeline
from src.extractor import DiskCachedExtractor, ExtractorError, FatalConfigError, GeminiExtractor
from src.schemas import Claim, Decision, PolicyRule


def _gemini_ok_bytes(amount: float = 18.00) -> bytes:
    extracted = {
        "vendor_name": "Test Cafe",
        "document_number": f"INV-{int(amount * 100)}",
        "document_date": "2026-12-10",
        "currency": "EUR",
        "total_amount": amount,
        "is_credit_note": False,
        "line_items": [
            {
                "description": "Lunch",
                "category": "meal",
                "amount": amount,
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
    body: dict[str, Any] = {
        "candidates": [{"content": {"parts": [{"text": json.dumps(extracted)}]}}]
    }
    return json.dumps(body).encode("utf-8")


def _write_claims_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ("id", "employee", "submitted_date", "amount_eur", "description", "document")
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _start_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def test_corrupt_cache_evicted_and_rewritten_atomically(tmp_path: Path) -> None:
    calls = 0
    ok_bytes = _gemini_ok_bytes(15.00)

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal calls
            calls += 1
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(ok_bytes)))
            self.end_headers()
            self.wfile.write(ok_bytes)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server, port = _start_server(_Handler)
    cache_dir = tmp_path / "cache"
    claim = Claim(
        id="1",
        employee="Ana",
        submitted_date="2026-12-10",
        amount_eur=Decimal("15.00"),
        description="Lunch",
        document="doc.pdf",
    )
    pdf_bytes = b"%PDF-1.4 valid"
    inner = GeminiExtractor(
        api_key="dummy-key",
        base_url=f"http://127.0.0.1:{port}",
        min_interval_seconds=0.0,
        base_backoff_seconds=0.0,
    )
    cached = DiskCachedExtractor(inner, cache_dir)
    cache_file = cached._cache_path(claim, pdf_bytes)
    cache_file.write_text("{corrupt truncated json", encoding="utf-8")

    try:
        first = cached.extract(claim, pdf_bytes)
        assert not cached.was_cache_hit(claim.id)
        second = cached.extract(claim, pdf_bytes)
        assert cached.was_cache_hit(claim.id)
    finally:
        inner.close()
        server.shutdown()
        server.server_close()

    assert calls == 1
    assert first == second
    assert not list(cache_dir.glob("*.tmp"))


def test_poison_pill_claim_degrades_to_manual_review_and_writes_scrubbed_audit_log(
    tmp_path: Path,
) -> None:
    req_index = 0
    ok_1 = _gemini_ok_bytes(10.00)
    ok_3 = _gemini_ok_bytes(20.00)
    leaked_email = "leak.person@example.com"
    leaked_key = "AQ.Ab8RN6DummyPoisonSecretKey1234567890"

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal req_index
            req_index += 1
            body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
            if "Claim ID: 2" in body:
                payload = json.dumps(
                    {"error": f"bad doc for {leaked_email} token={leaked_key}"}
                ).encode("utf-8")
                self.send_response(400)
            elif "Claim ID: 1" in body:
                payload = ok_1
                self.send_response(200)
            else:
                payload = ok_3
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        (docs_dir / name).write_bytes(f"%PDF-1.4 {name}".encode("utf-8"))

    claims_csv = tmp_path / "claims.csv"
    _write_claims_csv(
        claims_csv,
        [
            {"id": "1", "employee": "A", "submitted_date": "2026-12-10", "amount_eur": "10.00", "description": "Lunch", "document": "a.pdf"},
            {"id": "2", "employee": "B", "submitted_date": "2026-12-10", "amount_eur": "12.00", "description": "Lunch", "document": "b.pdf"},
            {"id": "3", "employee": "C", "submitted_date": "2026-12-10", "amount_eur": "20.00", "description": "Lunch", "document": "c.pdf"},
        ],
    )
    results_csv = tmp_path / "results.csv"
    audit_jsonl = tmp_path / "audit.jsonl"

    server, port = _start_server(_Handler)
    inner = GeminiExtractor(
        api_key="dummy-key",
        base_url=f"http://127.0.0.1:{port}",
        min_interval_seconds=0.0,
        base_backoff_seconds=0.0,
        max_retries=0,
    )
    cached = DiskCachedExtractor(inner, tmp_path / "cache")

    try:
        results = run_pipeline(
            claims_csv,
            docs_dir,
            results_csv,
            cached,
            audit_log_path=audit_jsonl,
            model_name="test-model",
        )
    finally:
        inner.close()
        server.shutdown()
        server.server_close()

    assert req_index == 3
    assert [r.decision for r in results] == [
        Decision.APPROVED,
        Decision.MANUAL_REVIEW,
        Decision.APPROVED,
    ]
    assert results[1].rule == PolicyRule.UNREADABLE_DOCUMENT

    audit_raw = audit_jsonl.read_text(encoding="utf-8")
    assert leaked_email not in audit_raw
    assert leaked_key not in audit_raw
    entries = [json.loads(line) for line in audit_raw.strip().splitlines()]
    assert len(entries) == 3
    assert entries[1]["rule"] == "UNREADABLE_DOCUMENT"
    assert entries[0]["pdf_sha256"] and entries[0]["model"] == "test-model"
    assert not list(tmp_path.glob("*.tmp"))


def test_auth_403_fails_fast(tmp_path: Path) -> None:
    calls = 0

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal calls
            calls += 1
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = b'{"error": "permission denied"}'
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.pdf").write_bytes(b"%PDF-1.4 a")
    (docs_dir / "b.pdf").write_bytes(b"%PDF-1.4 b")
    claims_csv = tmp_path / "claims.csv"
    _write_claims_csv(
        claims_csv,
        [
            {"id": "1", "employee": "A", "submitted_date": "2026-12-10", "amount_eur": "10.00", "description": "Lunch", "document": "a.pdf"},
            {"id": "2", "employee": "B", "submitted_date": "2026-12-10", "amount_eur": "10.00", "description": "Lunch", "document": "b.pdf"},
        ],
    )

    server, port = _start_server(_Handler)
    inner = GeminiExtractor(
        api_key="dummy-key",
        base_url=f"http://127.0.0.1:{port}",
        min_interval_seconds=0.0,
        base_backoff_seconds=0.0,
        max_retries=2,
    )
    try:
        with pytest.raises(FatalConfigError):
            run_pipeline(claims_csv, docs_dir, tmp_path / "results.csv", inner)
    finally:
        inner.close()
        server.shutdown()
        server.server_close()

    assert calls == 1


def test_circuit_breaker_trips_on_consecutive_outage(tmp_path: Path) -> None:
    calls = 0

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal calls
            calls += 1
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = b'{"error": "service unavailable"}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        (docs_dir / name).write_bytes(f"%PDF-1.4 {name}".encode("utf-8"))
    claims_csv = tmp_path / "claims.csv"
    _write_claims_csv(
        claims_csv,
        [
            {"id": "1", "employee": "A", "submitted_date": "2026-12-10", "amount_eur": "10.00", "description": "Lunch", "document": "a.pdf"},
            {"id": "2", "employee": "B", "submitted_date": "2026-12-10", "amount_eur": "10.00", "description": "Lunch", "document": "b.pdf"},
            {"id": "3", "employee": "C", "submitted_date": "2026-12-10", "amount_eur": "10.00", "description": "Lunch", "document": "c.pdf"},
        ],
    )

    server, port = _start_server(_Handler)
    inner = GeminiExtractor(
        api_key="dummy-key",
        base_url=f"http://127.0.0.1:{port}",
        min_interval_seconds=0.0,
        base_backoff_seconds=0.0,
        max_retries=0,
    )
    try:
        with pytest.raises(ExtractorError, match="Circuit breaker tripped"):
            run_pipeline(
                claims_csv,
                docs_dir,
                tmp_path / "results.csv",
                inner,
                max_consecutive_failures=2,
            )
    finally:
        inner.close()
        server.shutdown()
        server.server_close()

    assert calls == 2
