"""Replay tests using real captured Gemini JSON outputs (zero API quota, zero mocks)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from src.cli import load_claims
from src.policy import evaluate_claim
from src.schemas import Category, Decision, ExtractedReceipt

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.mark.parametrize(
    ("claim_id", "fixture_name", "expected_category", "expected_amount", "expected_decision"),
    [
        ("1", "claim_01_alcohol.json", Category.MEAL, Decimal("22.00"), Decision.REJECTED),
        (
            "17",
            "claim_17_multiline_hotel.json",
            Category.ACCOMMODATION,
            Decimal("140.00"),
            Decision.APPROVED,
        ),
        (
            "30",
            "claim_30_multicategory_bundle.json",
            Category.EQUIPMENT,
            Decimal("530.00"),
            Decision.MANUAL_REVIEW,
        ),
        (
            "33",
            "claim_33_late_taxi.json",
            Category.TRANSPORT,
            Decimal("12.00"),
            Decision.MANUAL_REVIEW,
        ),
    ],
)
def test_captured_real_extraction_replay(
    claim_id: str,
    fixture_name: str,
    expected_category: Category,
    expected_amount: Decimal,
    expected_decision: Decision,
) -> None:
    claims_by_id = {c.id: c for c in load_claims(REPO_ROOT / "claims.csv")}
    fixture_path = FIXTURES_DIR / fixture_name
    receipt = ExtractedReceipt.model_validate_json(fixture_path.read_text(encoding="utf-8"))
    result = evaluate_claim(claims_by_id[claim_id], receipt)

    assert result.category == expected_category
    assert result.amount_eur == expected_amount
    assert result.decision == expected_decision
    assert "\u2014" not in result.reasoning
