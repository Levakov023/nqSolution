"""Tests for file-level and semantic cross-document duplicate detection."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from src.cli import load_claims
from src.duplicates import build_file_duplicate_index, merge_semantic_duplicates
from src.schemas import Category, Claim, ExtractedLineItem, ExtractedReceipt

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_real_dataset_sha256_duplicates_detected() -> None:
    claims = load_claims(REPO_ROOT / "claims.csv")
    index = build_file_duplicate_index(claims, REPO_ROOT / "documents")

    assert index["8"].is_duplicate
    assert "23" in index["8"].other_claim_ids
    assert "identical file SHA-256" in index["8"].match_reasons

    assert index["23"].is_duplicate
    assert "8" in index["23"].other_claim_ids

    assert index["21"].is_duplicate
    assert "25" in index["21"].other_claim_ids
    assert "identical file SHA-256" in index["21"].match_reasons

    assert index["25"].is_duplicate
    assert "21" in index["25"].other_claim_ids

    assert not index["1"].is_duplicate
    assert not index["12"].is_duplicate


def test_semantic_duplicate_detection_by_invoice_number() -> None:
    c1 = Claim(
        id="101",
        employee="A",
        submitted_date="2026-12-01",
        amount_eur=Decimal("50.00"),
        description="Consulting",
        document="scan_a.pdf",
    )
    c2 = Claim(
        id="102",
        employee="A",
        submitted_date="2026-12-02",
        amount_eur=Decimal("50.00"),
        description="Consulting",
        document="scan_b.pdf",
    )
    receipts = {
        "101": ExtractedReceipt(
            vendor_name="Acme GmbH",
            document_number="INV-42",
            document_date="2026-12-01",
            total_amount=Decimal("50.00"),
            line_items=[
                ExtractedLineItem(
                    description="Consulting",
                    category=Category.SERVICES,
                    amount=Decimal("50.00"),
                )
            ],
        ),
        "102": ExtractedReceipt(
            vendor_name="acme gmbh",
            document_number="inv-42",
            document_date="2026-12-01",
            total_amount=Decimal("50.00"),
            line_items=[
                ExtractedLineItem(
                    description="Consulting",
                    category=Category.SERVICES,
                    amount=Decimal("50.00"),
                )
            ],
        ),
    }

    merged = merge_semantic_duplicates([c1, c2], receipts, {})
    assert merged["101"].other_claim_ids == ("102",)
    assert merged["102"].other_claim_ids == ("101",)
    assert "matching invoice number and vendor" in merged["101"].match_reasons
