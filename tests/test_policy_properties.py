"""Property-based safety invariant tests for evaluate_claim using Hypothesis."""

from __future__ import annotations

import re
from decimal import Decimal

from hypothesis import given, settings, strategies as st

from src.policy import evaluate_claim
from src.schemas import (
    BusinessPurposeStatus,
    Category,
    Claim,
    Decision,
    DuplicateInfo,
    ExtractedLineItem,
    ExtractedReceipt,
    TransportKind,
)

AMOUNT_FORMAT_RE = re.compile(r"^-?\d+\.\d{2}$")

_amounts = st.decimals(
    min_value=Decimal("-1000.00"),
    max_value=Decimal("1000.00"),
    allow_nan=False,
    allow_infinity=False,
    places=2,
)

_line_items = st.builds(
    ExtractedLineItem,
    description=st.text(min_size=1, max_size=24),
    category=st.sampled_from(list(Category)),
    amount=_amounts,
    contains_alcohol=st.booleans(),
    is_personal=st.booleans(),
    accommodation_nights=st.one_of(st.none(), st.integers(min_value=-1, max_value=14)),
    transport_kind=st.one_of(st.none(), st.sampled_from(list(TransportKind))),
)

_receipts = st.builds(
    ExtractedReceipt,
    vendor_name=st.text(min_size=1, max_size=20),
    document_number=st.one_of(st.none(), st.text(min_size=1, max_size=12)),
    document_date=st.one_of(st.none(), st.just("2026-12-10")),
    currency=st.sampled_from(["EUR", "eur", "USD", "RSD", "GBP"]),
    total_amount=_amounts,
    is_credit_note=st.booleans(),
    line_items=st.lists(_line_items, min_size=0, max_size=4),
    is_client_meal=st.booleans(),
    client_name=st.one_of(st.none(), st.just(""), st.just("Acme Ltd")),
    business_purpose_status=st.sampled_from(list(BusinessPurposeStatus)),
    anomaly_note=st.one_of(st.none(), st.text(min_size=0, max_size=40)),
    is_unreadable=st.booleans(),
)

_claims = st.builds(
    Claim,
    id=st.integers(min_value=1, max_value=999).map(str),
    employee=st.just("Employee"),
    submitted_date=st.just("2026-12-10"),
    amount_eur=_amounts,
    description=st.text(min_size=0, max_size=30),
    document=st.just("receipt.pdf"),
)

_dups = st.one_of(
    st.just(DuplicateInfo()),
    st.builds(
        DuplicateInfo,
        other_claim_ids=st.tuples(st.just("99")),
        match_reasons=st.tuples(st.just("identical file SHA-256")),
    ),
)


@settings(max_examples=150, deadline=None)
@given(claim=_claims, receipt=_receipts, dup_info=_dups)
def test_policy_safety_invariants(
    claim: Claim,
    receipt: ExtractedReceipt,
    dup_info: DuplicateInfo,
) -> None:
    result = evaluate_claim(claim, receipt, dup_info)

    # Pure determinism.
    assert result == evaluate_claim(claim, receipt, dup_info)

    # Exact output format contract.
    row = result.to_csv_dict()
    assert AMOUNT_FORMAT_RE.match(row["amount_eur"])
    assert "\u2014" not in row["reasoning"]
    assert row["reasoning"].strip()

    if result.decision == Decision.MANUAL_REVIEW:
        lower = result.reasoning.lower()
        assert any(word in lower for word in ("check", "verify", "confirm", "reconcile"))

    # Hard non-approval safety invariants.
    must_not_approve = (
        receipt.is_unreadable
        or not receipt.line_items
        or receipt.currency.strip().upper() != "EUR"
        or receipt.is_credit_note
        or receipt.total_amount < Decimal("0.00")
        or dup_info.is_duplicate
        or any(item.contains_alcohol for item in receipt.line_items)
        or any(item.is_personal for item in receipt.line_items)
        or claim.amount_eur != receipt.total_amount
        or receipt.business_purpose_status != BusinessPurposeStatus.CLEAR
    )
    if must_not_approve:
        assert result.decision != Decision.APPROVED
