"""Typed domain models, strict enums, and Decimal currency helpers."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


TWO_DECIMALS = Decimal("0.01")


def quantize_eur(value: Decimal | int | float | str) -> Decimal:
    """Convert a numeric value to a Decimal rounded to two decimal places."""
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid EUR amount: {value!r}") from exc
    quantized = dec.quantize(TWO_DECIMALS, rounding=ROUND_HALF_UP)
    if quantized == Decimal("-0.00"):
        return Decimal("0.00")
    return quantized


class Category(str, Enum):
    MEAL = "meal"
    TRANSPORT = "transport"
    ACCOMMODATION = "accommodation"
    EQUIPMENT = "equipment"
    SOFTWARE = "software"
    SERVICES = "services"
    OTHER = "other"


class Decision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class TransportKind(str, Enum):
    PUBLIC = "public"
    TAXI = "taxi"
    PARKING_OR_OTHER = "parking_or_other"


class BusinessPurposeStatus(str, Enum):
    CLEAR = "clear"
    DOUBTFUL = "doubtful"
    MISSING = "missing"


class Claim(BaseModel):
    id: str
    employee: str
    submitted_date: str
    amount_eur: Decimal
    description: str
    document: str

    @field_validator("amount_eur", mode="before")
    @classmethod
    def _coerce_amount(cls, value: Any) -> Decimal:
        return quantize_eur(value)


class ExtractedLineItem(BaseModel):
    description: str
    category: Category
    amount: Decimal
    contains_alcohol: bool = False
    is_personal: bool = False
    accommodation_nights: int | None = None
    transport_kind: TransportKind | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def _coerce_amount(cls, value: Any) -> Decimal:
        return quantize_eur(value)


class ExtractedReceipt(BaseModel):
    vendor_name: str
    document_number: str | None = None
    document_date: str | None = None
    currency: str = "EUR"
    total_amount: Decimal
    is_credit_note: bool = False
    line_items: list[ExtractedLineItem] = Field(default_factory=list)
    is_client_meal: bool = False
    client_name: str | None = None
    business_purpose_status: BusinessPurposeStatus = BusinessPurposeStatus.CLEAR
    anomaly_note: str | None = None
    is_unreadable: bool = False

    @field_validator("total_amount", mode="before")
    @classmethod
    def _coerce_total(cls, value: Any) -> Decimal:
        return quantize_eur(value)


@dataclass(frozen=True)
class DuplicateInfo:
    other_claim_ids: tuple[str, ...] = ()
    match_reasons: tuple[str, ...] = ()

    @property
    def is_duplicate(self) -> bool:
        return bool(self.other_claim_ids)


@dataclass(frozen=True)
class ClaimResult:
    id: str
    category: Category
    amount_eur: Decimal
    decision: Decision
    reasoning: str

    def to_csv_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "category": self.category.value,
            "amount_eur": f"{quantize_eur(self.amount_eur):.2f}",
            "decision": self.decision.value,
            "reasoning": self.reasoning,
        }
