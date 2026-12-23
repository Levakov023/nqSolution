"""Parametrized offline boundary tests for the pure policy engine (no mocks)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.policy import evaluate_claim, resolve_dominant_category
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


def _claim(
    amount: str,
    description: str = "Valid business expense",
    claim_id: str = "1",
    document: str = "doc.pdf",
) -> Claim:
    return Claim(
        id=claim_id,
        employee="Employee",
        submitted_date="2026-12-10",
        amount_eur=Decimal(amount),
        description=description,
        document=document,
    )


def _receipt(
    total: str,
    line_items: list[ExtractedLineItem],
    **kwargs: object,
) -> ExtractedReceipt:
    return ExtractedReceipt(
        vendor_name="Vendor Ltd",
        total_amount=Decimal(total),
        line_items=line_items,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("amount", "is_client_meal", "client_name", "expected_decision"),
    [
        ("30.00", False, None, Decision.APPROVED),
        ("30.01", False, None, Decision.REJECTED),
        ("80.00", True, "Omega Ltd", Decision.APPROVED),
        ("80.01", True, "Omega Ltd", Decision.REJECTED),
        ("60.00", True, None, Decision.REJECTED),
        ("30.00", True, None, Decision.APPROVED),
    ],
)
def test_meal_limits(
    amount: str,
    is_client_meal: bool,
    client_name: str | None,
    expected_decision: Decision,
) -> None:
    claim = _claim(amount, description="Meal")
    receipt = _receipt(
        amount,
        [ExtractedLineItem(description="Lunch", category=Category.MEAL, amount=Decimal(amount))],
        is_client_meal=is_client_meal,
        client_name=client_name,
    )
    result = evaluate_claim(claim, receipt)
    assert result.category == Category.MEAL
    assert result.decision == expected_decision
    assert result.amount_eur == Decimal(amount)


@pytest.mark.parametrize(
    ("total", "nights", "expected_decision"),
    [
        ("120.00", 1, Decision.APPROVED),
        ("120.01", 1, Decision.REJECTED),
        ("240.00", 2, Decision.APPROVED),
        ("240.01", 2, Decision.REJECTED),
        ("180.00", None, Decision.MANUAL_REVIEW),
    ],
)
def test_accommodation_per_night_boundaries(
    total: str,
    nights: int | None,
    expected_decision: Decision,
) -> None:
    claim = _claim(total, description="Hotel stay")
    receipt = _receipt(
        total,
        [
            ExtractedLineItem(
                description="Room",
                category=Category.ACCOMMODATION,
                amount=Decimal(total),
                accommodation_nights=nights,
            )
        ],
    )
    result = evaluate_claim(claim, receipt)
    assert result.category == Category.ACCOMMODATION
    assert result.decision == expected_decision


def test_multi_line_accommodation_folio_approved() -> None:
    claim = _claim("140.00", description="Business trip Belgrade, 1 night")
    receipt = _receipt(
        "140.00",
        [
            ExtractedLineItem(
                description="Single room, 1 night",
                category=Category.ACCOMMODATION,
                amount=Decimal("110.00"),
                accommodation_nights=1,
            ),
            ExtractedLineItem(
                description="Dinner, hotel restaurant",
                category=Category.MEAL,
                amount=Decimal("20.00"),
            ),
            ExtractedLineItem(
                description="Parking",
                category=Category.TRANSPORT,
                amount=Decimal("10.00"),
                transport_kind=TransportKind.PARKING_OR_OTHER,
            ),
        ],
    )
    result = evaluate_claim(claim, receipt)
    assert result.category == Category.ACCOMMODATION
    assert result.decision == Decision.APPROVED
    assert result.amount_eur == Decimal("140.00")


def test_multi_category_equipment_bundle_goes_to_manual_review() -> None:
    claim = _claim("530.00", description="Laptop, license and setup")
    items = [
        ExtractedLineItem(
            description="Laptop",
            category=Category.EQUIPMENT,
            amount=Decimal("400.00"),
        ),
        ExtractedLineItem(
            description="Office license",
            category=Category.SOFTWARE,
            amount=Decimal("100.00"),
        ),
        ExtractedLineItem(
            description="Installation and setup",
            category=Category.SERVICES,
            amount=Decimal("30.00"),
        ),
    ]
    assert resolve_dominant_category(items) == Category.EQUIPMENT
    result = evaluate_claim(claim, _receipt("530.00", items))
    assert result.category == Category.EQUIPMENT
    assert result.decision == Decision.MANUAL_REVIEW
    assert "200.00" in result.reasoning


@pytest.mark.parametrize(
    "category",
    [Category.EQUIPMENT, Category.SOFTWARE, Category.SERVICES],
)
@pytest.mark.parametrize(
    ("amount", "expected_decision"),
    [
        ("200.00", Decision.APPROVED),
        ("200.01", Decision.MANUAL_REVIEW),
    ],
)
def test_equipment_software_services_threshold(
    category: Category,
    amount: str,
    expected_decision: Decision,
) -> None:
    claim = _claim(amount, description="Purchase")
    receipt = _receipt(
        amount,
        [ExtractedLineItem(description="Item", category=category, amount=Decimal(amount))],
    )
    result = evaluate_claim(claim, receipt)
    assert result.category == category
    assert result.decision == expected_decision


def test_credit_note_goes_to_manual_review() -> None:
    claim = _claim("-20.00", description="Refund for returned mouse")
    receipt = _receipt(
        "-20.00",
        [
            ExtractedLineItem(
                description="Refund: wireless mouse",
                category=Category.EQUIPMENT,
                amount=Decimal("-20.00"),
            )
        ],
        is_credit_note=True,
    )
    result = evaluate_claim(claim, receipt)
    assert result.decision == Decision.MANUAL_REVIEW
    assert result.amount_eur == Decimal("-20.00")
    assert "check" in result.reasoning.lower()


def test_duplicate_document_goes_to_manual_review() -> None:
    claim = _claim("40.00", description="Business card printing", claim_id="21")
    receipt = _receipt(
        "40.00",
        [
            ExtractedLineItem(
                description="Business card printing",
                category=Category.SERVICES,
                amount=Decimal("40.00"),
            )
        ],
    )
    dup = DuplicateInfo(other_claim_ids=("25",), match_reasons=("identical file SHA-256",))
    result = evaluate_claim(claim, receipt, dup)
    assert result.decision == Decision.MANUAL_REVIEW
    assert "25" in result.reasoning


def test_alcohol_rejected() -> None:
    claim = _claim("22.00", description="Lunch with client, Beta Ltd")
    receipt = _receipt(
        "22.00",
        [
            ExtractedLineItem(
                description="Draft beer 0.5 l",
                category=Category.MEAL,
                amount=Decimal("12.00"),
                contains_alcohol=True,
            ),
            ExtractedLineItem(
                description="Plum brandy",
                category=Category.MEAL,
                amount=Decimal("10.00"),
                contains_alcohol=True,
            ),
        ],
        is_client_meal=True,
        client_name="Beta Ltd",
    )
    result = evaluate_claim(claim, receipt)
    assert result.decision == Decision.REJECTED
    assert "alcohol" in result.reasoning.lower()


def test_personal_expense_rejected() -> None:
    claim = _claim("90.00", description="Headset for online meetings")
    receipt = _receipt(
        "90.00",
        [
            ExtractedLineItem(
                description="Wireless game controller",
                category=Category.OTHER,
                amount=Decimal("60.00"),
                is_personal=True,
            ),
            ExtractedLineItem(
                description="Video game",
                category=Category.OTHER,
                amount=Decimal("30.00"),
                is_personal=True,
            ),
        ],
    )
    result = evaluate_claim(claim, receipt)
    assert result.decision == Decision.REJECTED
    assert "personal" in result.reasoning.lower()


def test_amount_mismatch_rejected_with_document_amount() -> None:
    claim = _claim("30.00", description="Bus to the airport")
    receipt = _receipt(
        "10.00",
        [
            ExtractedLineItem(
                description="Airport bus ticket",
                category=Category.TRANSPORT,
                amount=Decimal("10.00"),
                transport_kind=TransportKind.PUBLIC,
            )
        ],
    )
    result = evaluate_claim(claim, receipt)
    assert result.decision == Decision.REJECTED
    assert result.amount_eur == Decimal("10.00")


def test_business_purpose_missing_and_doubtful() -> None:
    claim_missing = _claim("60.00", description="misc")
    receipt_missing = _receipt(
        "60.00",
        [
            ExtractedLineItem(
                description="Services as agreed",
                category=Category.SERVICES,
                amount=Decimal("60.00"),
            )
        ],
        business_purpose_status=BusinessPurposeStatus.MISSING,
    )
    res_missing = evaluate_claim(claim_missing, receipt_missing)
    assert res_missing.decision == Decision.REJECTED

    claim_doubtful = _claim("12.00", description="Taxi, business meeting")
    receipt_doubtful = _receipt(
        "12.00",
        [
            ExtractedLineItem(
                description="Taxi ride Saturday 03:10",
                category=Category.TRANSPORT,
                amount=Decimal("12.00"),
                transport_kind=TransportKind.TAXI,
            )
        ],
        business_purpose_status=BusinessPurposeStatus.DOUBTFUL,
        anomaly_note="Ride occurred on Saturday at 03:10 in a nightlife area",
    )
    res_doubtful = evaluate_claim(claim_doubtful, receipt_doubtful)
    assert res_doubtful.decision == Decision.MANUAL_REVIEW
    assert "03:10" in res_doubtful.reasoning


def test_non_eur_currency_goes_to_manual_review() -> None:
    claim = _claim("100.00", description="Software subscription")
    receipt = _receipt(
        "108.50",
        [
            ExtractedLineItem(
                description="Subscription",
                category=Category.SOFTWARE,
                amount=Decimal("108.50"),
            )
        ],
        currency="USD",
    )
    result = evaluate_claim(claim, receipt)
    assert result.decision == Decision.MANUAL_REVIEW
    assert result.amount_eur == Decimal("100.00")
    assert "USD" in result.reasoning
