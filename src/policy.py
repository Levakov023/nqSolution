"""Pure deterministic expense policy evaluation using Decimal arithmetic."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from src.schemas import (
    BusinessPurposeStatus,
    Category,
    Claim,
    ClaimResult,
    Decision,
    DuplicateInfo,
    ExtractedLineItem,
    ExtractedReceipt,
    PolicyRule,
    TransportKind,
    quantize_eur,
)

MEAL_LIMIT_EUR = Decimal("30.00")
CLIENT_MEAL_LIMIT_EUR = Decimal("80.00")
ACCOMMODATION_PER_NIGHT_LIMIT_EUR = Decimal("120.00")
EQUIPMENT_SOFTWARE_SERVICES_APPROVAL_LIMIT_EUR = Decimal("200.00")


def resolve_dominant_category(line_items: Sequence[ExtractedLineItem]) -> Category:
    """Return the category with the largest absolute line-item total."""
    if not line_items:
        return Category.OTHER
    totals: dict[Category, Decimal] = {}
    for item in line_items:
        totals[item.category] = totals.get(item.category, Decimal("0.00")) + abs(
            quantize_eur(item.amount)
        )
    return max(totals.items(), key=lambda pair: pair[1])[0]


def _sanitize_text(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-").strip()


def _format_item_list(descriptions: Sequence[str], limit: int = 3) -> str:
    cleaned = [_sanitize_text(d) for d in descriptions if d.strip()]
    if not cleaned:
        return "unspecified item"
    shown = ", ".join(cleaned[:limit])
    if len(cleaned) > limit:
        return f"{shown}, and {len(cleaned) - limit} more"
    return shown


def _check_accommodation(
    claim: Claim,
    category: Category,
    doc_amount: Decimal,
    accom_items: Sequence[ExtractedLineItem],
) -> ClaimResult | None:
    accom_subtotal = sum((quantize_eur(i.amount) for i in accom_items), Decimal("0.00"))
    if accom_subtotal <= Decimal("0.00"):
        return None

    missing_nights = any(
        i.accommodation_nights is None or i.accommodation_nights <= 0 for i in accom_items
    )
    if missing_nights:
        if accom_subtotal > ACCOMMODATION_PER_NIGHT_LIMIT_EUR:
            return ClaimResult(
                id=claim.id,
                category=category,
                amount_eur=doc_amount,
                decision=Decision.MANUAL_REVIEW,
                reasoning=(
                    f"Accommodation charge is {accom_subtotal:.2f} EUR, but the number of nights "
                    "is missing or unclear. Check the stay dates on the invoice to confirm the "
                    "per-night rate does not exceed 120.00 EUR."
                ),
                rule=PolicyRule.RULE_3_ACCOMMODATION_MISSING_NIGHTS,
            )
        return None

    total_nights = sum(int(i.accommodation_nights) for i in accom_items if i.accommodation_nights)
    limit_total = ACCOMMODATION_PER_NIGHT_LIMIT_EUR * Decimal(total_nights)
    if accom_subtotal > limit_total:
        per_night = quantize_eur(accom_subtotal / Decimal(total_nights))
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.REJECTED,
            reasoning=(
                f"Accommodation rate of {per_night:.2f} EUR per night ({accom_subtotal:.2f} EUR "
                f"across {total_nights} night(s)) exceeds the 120.00 EUR per-night policy limit."
            ),
            rule=PolicyRule.RULE_3_ACCOMMODATION_OVER_LIMIT,
        )
    return None


def _check_meals(
    claim: Claim,
    category: Category,
    doc_amount: Decimal,
    receipt: ExtractedReceipt,
    meal_items: Sequence[ExtractedLineItem],
) -> ClaimResult | None:
    meal_subtotal = sum((quantize_eur(i.amount) for i in meal_items), Decimal("0.00"))
    if meal_subtotal <= Decimal("0.00"):
        return None

    has_client_name = bool(receipt.client_name and receipt.client_name.strip())
    if receipt.is_client_meal:
        if has_client_name:
            if meal_subtotal > CLIENT_MEAL_LIMIT_EUR:
                return ClaimResult(
                    id=claim.id,
                    category=category,
                    amount_eur=doc_amount,
                    decision=Decision.REJECTED,
                    reasoning=(
                        f"Client meal with {_sanitize_text(receipt.client_name)} totals "
                        f"{meal_subtotal:.2f} EUR, exceeding the 80.00 EUR client meal limit."
                    ),
                    rule=PolicyRule.RULE_1_CLIENT_MEAL_OVER_LIMIT,
                )
            return None
        if meal_subtotal > MEAL_LIMIT_EUR:
            return ClaimResult(
                id=claim.id,
                category=category,
                amount_eur=doc_amount,
                decision=Decision.REJECTED,
                reasoning=(
                    f"Meal totals {meal_subtotal:.2f} EUR, exceeding the 30.00 EUR standard limit "
                    "because no client name is stated to qualify for the 80.00 EUR client meal cap."
                ),
                rule=PolicyRule.RULE_1_CLIENT_MEAL_MISSING_NAME,
            )
        return None

    if meal_subtotal > MEAL_LIMIT_EUR:
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.REJECTED,
            reasoning=(
                f"Meal expense totals {meal_subtotal:.2f} EUR, exceeding the 30.00 EUR limit for "
                "non-client meals."
            ),
            rule=PolicyRule.RULE_1_MEAL_OVER_LIMIT,
        )
    return None


def _build_approval_reasoning(
    category: Category,
    doc_amount: Decimal,
    receipt: ExtractedReceipt,
    accom_items: Sequence[ExtractedLineItem],
    meal_items: Sequence[ExtractedLineItem],
    transport_items: Sequence[ExtractedLineItem],
) -> str:
    if category == Category.ACCOMMODATION and accom_items:
        total_nights = sum(
            int(i.accommodation_nights)
            for i in accom_items
            if i.accommodation_nights and i.accommodation_nights > 0
        )
        accom_subtotal = sum((quantize_eur(i.amount) for i in accom_items), Decimal("0.00"))
        if total_nights > 0:
            per_night = quantize_eur(accom_subtotal / Decimal(total_nights))
            return (
                f"Accommodation ({per_night:.2f} EUR/night over {total_nights} night(s)) matches "
                f"the claimed amount of {doc_amount:.2f} EUR and meets the 120.00 EUR/night limit."
            )
    if category == Category.MEAL and meal_items:
        if receipt.is_client_meal and receipt.client_name and receipt.client_name.strip():
            return (
                f"Client meal with {_sanitize_text(receipt.client_name)} ({doc_amount:.2f} EUR) has a "
                "clear business purpose, no alcohol, and is within the 80.00 EUR client limit."
            )
        return (
            f"Meal expense ({doc_amount:.2f} EUR) has a clear business purpose, no alcohol, and "
            "is within the 30.00 EUR limit."
        )
    if category == Category.TRANSPORT and transport_items:
        kinds = {i.transport_kind for i in transport_items}
        if TransportKind.TAXI in kinds:
            return (
                f"Business taxi expense ({doc_amount:.2f} EUR) matches the document and has a "
                "clear business purpose."
            )
        return (
            f"Public transport expense ({doc_amount:.2f} EUR) matches the document and is "
            "approved under policy."
        )
    if category in {Category.EQUIPMENT, Category.SOFTWARE, Category.SERVICES}:
        return (
            f"{category.value.capitalize()} expense ({doc_amount:.2f} EUR) matches the document, "
            "has a clear business purpose, and is within the 200.00 EUR auto-approval limit."
        )
    return (
        f"Expense ({doc_amount:.2f} EUR, category {category.value}) matches the document and "
        "complies with company policy."
    )


def evaluate_claim(
    claim: Claim,
    receipt: ExtractedReceipt,
    dup_info: DuplicateInfo | None = None,
) -> ClaimResult:
    """Evaluate a claim and its extracted document facts against all 10 policy rules."""
    category = resolve_dominant_category(receipt.line_items)
    claim_amount = quantize_eur(claim.amount_eur)
    doc_amount = quantize_eur(receipt.total_amount)

    if receipt.is_unreadable or not receipt.line_items:
        fallback_amount = (
            claim_amount if receipt.is_unreadable and doc_amount == Decimal("0.00") else doc_amount
        )
        note = f" ({_sanitize_text(receipt.anomaly_note)})" if receipt.anomaly_note else ""
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=fallback_amount,
            decision=Decision.MANUAL_REVIEW,
            reasoning=(
                f"Document could not be extracted reliably{note}. "
                "Check the attached PDF manually to verify category, EUR total, and policy compliance."
            ),
            rule=PolicyRule.UNREADABLE_DOCUMENT,
        )

    currency = receipt.currency.strip().upper()
    if currency != "EUR":
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=claim_amount,
            decision=Decision.MANUAL_REVIEW,
            reasoning=(
                f"Document currency is {currency} ({doc_amount:.2f} {currency}), not EUR. "
                "Check the official exchange rate to verify that the claimed EUR amount matches."
            ),
            rule=PolicyRule.NON_EUR_CURRENCY,
        )

    if receipt.is_credit_note or doc_amount < Decimal("0.00"):
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.MANUAL_REVIEW,
            reasoning=(
                f"Document is a credit note for {doc_amount:.2f} EUR. "
                "Check the original expense claim and reconcile this refund against reimbursement records."
            ),
            rule=PolicyRule.RULE_10_CREDIT_NOTE,
        )

    if dup_info is not None and dup_info.is_duplicate:
        other_ids = ", ".join(dup_info.other_claim_ids)
        reasons = ", ".join(dup_info.match_reasons)
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.MANUAL_REVIEW,
            reasoning=(
                f"Duplicate document detected with claim(s) {other_ids} ({reasons}). "
                "Check both submissions to ensure this expense is reimbursed at most once."
            ),
            rule=PolicyRule.RULE_9_DUPLICATE_DOCUMENT,
        )

    alcohol_items = [i.description for i in receipt.line_items if i.contains_alcohol]
    if alcohol_items:
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.REJECTED,
            reasoning=(
                f"Receipt includes alcohol ({_format_item_list(alcohol_items)}), "
                "which is not reimbursed under company expense policy."
            ),
            rule=PolicyRule.RULE_5_ALCOHOL,
        )

    personal_items = [i.description for i in receipt.line_items if i.is_personal]
    if personal_items:
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.REJECTED,
            reasoning=(
                f"Receipt contains personal items ({_format_item_list(personal_items)}), "
                "which are not reimbursed under company expense policy."
            ),
            rule=PolicyRule.RULE_6_PERSONAL_EXPENSE,
        )

    if claim_amount != doc_amount:
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.REJECTED,
            reasoning=(
                f"Claimed amount ({claim_amount:.2f} EUR) does not match the attached document "
                f"total ({doc_amount:.2f} EUR)."
            ),
            rule=PolicyRule.RULE_8_AMOUNT_MISMATCH,
        )

    if receipt.business_purpose_status == BusinessPurposeStatus.MISSING:
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.REJECTED,
            reasoning=(
                "Neither the claim description nor the attached document states a clear business "
                "purpose, which is required for reimbursement."
            ),
            rule=PolicyRule.RULE_7_MISSING_BUSINESS_PURPOSE,
        )

    if receipt.business_purpose_status == BusinessPurposeStatus.DOUBTFUL:
        detail = (
            _sanitize_text(receipt.anomaly_note).rstrip(".")
            if receipt.anomaly_note and receipt.anomaly_note.strip()
            else "receipt timing or details conflict with the claimed business purpose"
        )
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.MANUAL_REVIEW,
            reasoning=(
                f"Business purpose is questionable: {detail}. "
                "Check with the employee to confirm whether this was a legitimate business expense."
            ),
            rule=PolicyRule.RULE_7_DOUBTFUL_BUSINESS_PURPOSE,
        )

    accom_items = [i for i in receipt.line_items if i.category == Category.ACCOMMODATION]
    accom_result = _check_accommodation(claim, category, doc_amount, accom_items)
    if accom_result is not None:
        return accom_result

    meal_items = [i for i in receipt.line_items if i.category == Category.MEAL]
    meal_result = _check_meals(claim, category, doc_amount, receipt, meal_items)
    if meal_result is not None:
        return meal_result

    ess_categories = {Category.EQUIPMENT, Category.SOFTWARE, Category.SERVICES}
    ess_subtotal = sum(
        (quantize_eur(i.amount) for i in receipt.line_items if i.category in ess_categories),
        Decimal("0.00"),
    )
    if (
        category in ess_categories
        and (
            doc_amount > EQUIPMENT_SOFTWARE_SERVICES_APPROVAL_LIMIT_EUR
            or ess_subtotal > EQUIPMENT_SOFTWARE_SERVICES_APPROVAL_LIMIT_EUR
        )
    ):
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.MANUAL_REVIEW,
            reasoning=(
                f"{category.value.capitalize()} expense totals {doc_amount:.2f} EUR, exceeding "
                "the 200.00 EUR auto-approval threshold. Check budget and manager approval before paying."
            ),
            rule=PolicyRule.RULE_4_OVER_200_MANUAL_REVIEW,
        )

    if category == Category.OTHER and doc_amount > EQUIPMENT_SOFTWARE_SERVICES_APPROVAL_LIMIT_EUR:
        return ClaimResult(
            id=claim.id,
            category=category,
            amount_eur=doc_amount,
            decision=Decision.MANUAL_REVIEW,
            reasoning=(
                f"Expense in category other totals {doc_amount:.2f} EUR, exceeding 200.00 EUR. "
                "Check category eligibility and manager approval before reimbursing."
            ),
            rule=PolicyRule.OTHER_OVER_200_MANUAL_REVIEW,
        )

    transport_items = [i for i in receipt.line_items if i.category == Category.TRANSPORT]
    return ClaimResult(
        id=claim.id,
        category=category,
        amount_eur=doc_amount,
        decision=Decision.APPROVED,
        reasoning=_build_approval_reasoning(
            category, doc_amount, receipt, accom_items, meal_items, transport_items
        ),
        rule=PolicyRule.POLICY_COMPLIANT_APPROVED,
    )
