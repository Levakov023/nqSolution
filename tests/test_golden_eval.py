"""Golden-set regression checks (offline results check and gated live Gemini eval)."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from src.cli import _resolve_setting, load_claims
from src.duplicates import build_file_duplicate_index
from src.extractor import DEFAULT_MODEL, GeminiExtractor
from src.policy import evaluate_claim

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_set.json"
RESULTS_PATH = REPO_ROOT / "results.csv"


def _load_golden_set() -> dict[str, dict[str, Any]]:
    return json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))


def _assert_golden_row(
    claim_id: str,
    actual_category: str,
    actual_amount: str,
    actual_decision: str,
    reasoning: str,
    expected: dict[str, Any],
) -> None:
    case = expected["case"]
    if expected["decision"] != "APPROVED":
        assert actual_decision != "APPROVED", (
            f"False approval on golden claim {claim_id} ({case})"
        )
    assert actual_category == expected["category"], (
        f"Claim {claim_id} ({case}): category {actual_category!r} != {expected['category']!r}"
    )
    diff = abs(Decimal(actual_amount) - Decimal(expected["amount_eur"]))
    assert diff <= Decimal("0.01"), (
        f"Claim {claim_id} ({case}): amount {actual_amount} != {expected['amount_eur']}"
    )
    assert actual_decision == expected["decision"], (
        f"Claim {claim_id} ({case}): decision {actual_decision!r} != {expected['decision']!r}"
    )
    text = reasoning.strip()
    assert text, f"Claim {claim_id} ({case}): empty reasoning"
    assert "\u2014" not in text, f"Claim {claim_id} ({case}): em dash in reasoning"
    if actual_decision == "MANUAL_REVIEW":
        assert any(
            word in text.lower() for word in ("check", "verify", "confirm", "reconcile")
        ), f"Claim {claim_id} ({case}): MANUAL_REVIEW reasoning lacks reviewer instruction"


def test_golden_set_offline_regression() -> None:
    golden = _load_golden_set()
    with RESULTS_PATH.open("r", encoding="utf-8", newline="") as fh:
        rows_by_id = {row["id"]: row for row in csv.DictReader(fh)}

    for claim_id, expected in golden.items():
        assert claim_id in rows_by_id, f"Golden claim {claim_id} missing from results.csv"
        row = rows_by_id[claim_id]
        _assert_golden_row(
            claim_id=claim_id,
            actual_category=row["category"],
            actual_amount=row["amount_eur"],
            actual_decision=row["decision"],
            reasoning=row["reasoning"],
            expected=expected,
        )


@pytest.mark.live_eval
def test_golden_set_live_gemini_eval() -> None:
    env_file = REPO_ROOT / ".env"
    api_key = _resolve_setting("GEMINI_API_KEY", env_file)
    if not api_key:
        pytest.skip("GEMINI_API_KEY not configured")

    model = _resolve_setting("GEMINI_MODEL", env_file, DEFAULT_MODEL) or DEFAULT_MODEL
    claims = load_claims(REPO_ROOT / "claims.csv")
    claims_by_id = {claim.id: claim for claim in claims}
    documents_dir = REPO_ROOT / "documents"
    file_dup_index = build_file_duplicate_index(claims, documents_dir)
    golden = _load_golden_set()

    extractor = GeminiExtractor(api_key=api_key, model=model, min_interval_seconds=4.5)
    try:
        for claim_id, expected in golden.items():
            claim = claims_by_id[claim_id]
            pdf_bytes = (documents_dir / claim.document).read_bytes()
            receipt = extractor.extract(claim, pdf_bytes)
            result = evaluate_claim(claim, receipt, file_dup_index.get(claim_id))
            _assert_golden_row(
                claim_id=claim_id,
                actual_category=result.category.value,
                actual_amount=f"{result.amount_eur:.2f}",
                actual_decision=result.decision.value,
                reasoning=result.reasoning,
                expected=expected,
            )
    finally:
        extractor.close()
