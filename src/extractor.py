"""Multimodal PDF fact extraction via Gemini REST API with caching and retries."""

from __future__ import annotations

import base64
import hashlib
import logging
import random
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import httpx

from src.io_utils import atomic_write_text
from src.schemas import (
    BusinessPurposeStatus,
    Category,
    Claim,
    ExtractedReceipt,
    TransportKind,
)

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1"
DEFAULT_MODEL = "gemini-flash-lite-latest"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

# Flat OpenAPI subset schema accepted by Gemini v1beta (no $defs or anyOf).
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "vendor_name": {"type": "STRING"},
        "document_number": {"type": "STRING", "nullable": True},
        "document_date": {"type": "STRING", "nullable": True},
        "currency": {"type": "STRING"},
        "total_amount": {"type": "NUMBER"},
        "is_credit_note": {"type": "BOOLEAN"},
        "line_items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "description": {"type": "STRING"},
                    "category": {
                        "type": "STRING",
                        "enum": [c.value for c in Category],
                    },
                    "amount": {"type": "NUMBER"},
                    "contains_alcohol": {"type": "BOOLEAN"},
                    "is_personal": {"type": "BOOLEAN"},
                    "accommodation_nights": {"type": "INTEGER", "nullable": True},
                    "transport_kind": {
                        "type": "STRING",
                        "enum": [t.value for t in TransportKind],
                        "nullable": True,
                    },
                },
                "required": [
                    "description",
                    "category",
                    "amount",
                    "contains_alcohol",
                    "is_personal",
                    "accommodation_nights",
                    "transport_kind",
                ],
            },
        },
        "is_client_meal": {"type": "BOOLEAN"},
        "client_name": {"type": "STRING", "nullable": True},
        "business_purpose_status": {
            "type": "STRING",
            "enum": [s.value for s in BusinessPurposeStatus],
        },
        "anomaly_note": {"type": "STRING", "nullable": True},
        "is_unreadable": {"type": "BOOLEAN"},
    },
    "required": [
        "vendor_name",
        "document_number",
        "document_date",
        "currency",
        "total_amount",
        "is_credit_note",
        "line_items",
        "is_client_meal",
        "client_name",
        "business_purpose_status",
        "anomaly_note",
        "is_unreadable",
    ],
}

EXTRACTION_SYSTEM_INSTRUCTIONS = """\
You are an expense document extraction engine. Extract structured facts from the
attached PDF invoice or receipt together with the employee's claim metadata.
Do not make an approval decision; only report accurate facts from the evidence.

Classification rules for each line item (classify by WHAT was purchased, never by vendor name alone):
- "meal": food and drinks at restaurants, cafes, bakeries, or hotel restaurants.
- "transport": bus, airport bus, intercity bus, train, metro, tram, city transit pass, taxi, or parking.
- "accommodation": overnight hotel/lodging room stays only.
- "equipment": physical work IT hardware (laptop, monitor, keyboard, mouse, headset, cables).
- "software": software licenses, SaaS subscriptions, and digital asset/icon licenses.
- "services": meeting/conference/workshop room or venue rental (even when billed by a hotel or car dealership), coworking day passes, printing, translation, installation/setup, and consulting/agency services.
- "other": online courses, technical books, training materials, personal/leisure/gaming items, or anything outside the categories above.

Field rules:
- Set currency to the 3-letter ISO currency code shown on the document (e.g. "EUR").
- Set total_amount exactly as printed on the document (negative for credit notes/refunds).
- Set is_credit_note to true if the document is a credit note/refund or has a negative total.
- For every "accommodation" line item, set accommodation_nights to the integer number of nights covered by that specific line item (e.g. 1 for "Room, 1 night (08.12-09.12)"). Use null for non-accommodation items or if nights cannot be determined.
- For every "transport" line item, set transport_kind: "public" for bus, airport bus, intercity bus, train, metro, tram, or monthly public transit passes; "taxi" for taxi/rideshare rides; "parking_or_other" for parking. Use null for non-transport items.
- Set contains_alcohol to true for beer, wine, brandy, spirits, cocktails, or any alcoholic beverage.
- Set is_personal to true for personal or leisure consumer goods (such as video games or game controllers), even if the claim description mislabels them as work equipment. Classify personal leisure/gaming items under "other".
- Set is_client_meal to true only when the claim indicates a meal with an external client. Populate client_name only when a specific client/company name is stated (e.g. "Omega Ltd"), otherwise null.
- Set business_purpose_status:
  - "clear": claim description and receipt together establish a plausible work purpose (ignore minor spelling typos in the claim description such as "meetng with cleint").
  - "doubtful": the employee states a business purpose, but receipt details strongly conflict with normal business activity and require manager verification (for example, a taxi receipt at 03:10 on a Saturday morning from a nightlife street claimed as a business meeting).
  - "missing": the claim description is a vague placeholder (such as "misc" or "Expenses") and the document items are generic ("Services as agreed", "Item 1", "Item 2") with no identifiable business purpose.
- Populate anomaly_note with a brief factual observation whenever contains_alcohol, is_personal, is_credit_note, claim-vs-document mismatch, or business_purpose_status != "clear" applies; otherwise null.
- Set is_unreadable to true only if the PDF cannot be read reliably.
"""


class ExtractorError(RuntimeError):
    """Per-document extraction failure."""


class FatalConfigError(ExtractorError):
    """Non-recoverable authentication, permission, or configuration error."""


class ReceiptExtractor(Protocol):
    def extract(self, claim: Claim, pdf_bytes: bytes) -> ExtractedReceipt: ...


def _build_user_prompt(claim: Claim) -> str:
    return (
        f"{EXTRACTION_SYSTEM_INSTRUCTIONS}\n"
        "Employee claim metadata:\n"
        f"- Claim ID: {claim.id}\n"
        f"- Submitted date: {claim.submitted_date}\n"
        f"- Claimed amount (EUR): {claim.amount_eur:.2f}\n"
        f"- Claim description: {claim.description}\n"
        f"- Attached filename: {claim.document}\n"
    )


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


class GeminiExtractor:
    """Calls Gemini generateContent with inline PDF data and structured JSON output."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        min_interval_seconds: float = 4.5,
        max_retries: int = 5,
        timeout_seconds: float = 45.0,
        base_backoff_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise FatalConfigError("GEMINI_API_KEY is missing or empty.")
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._base_url = base_url.rstrip("/")
        self._min_interval_seconds = max(0.0, min_interval_seconds)
        self._max_retries = max(0, max_retries)
        self._timeout_seconds = timeout_seconds
        self._base_backoff_seconds = max(0.0, base_backoff_seconds)
        self._sleep = sleep_fn
        self._client = client
        self._owns_client = client is None
        self._last_request_monotonic: float | None = None

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout_seconds)
        return self._client

    def _wait_for_rate_slot(self) -> None:
        if self._min_interval_seconds <= 0 or self._last_request_monotonic is None:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        remaining = self._min_interval_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def _compute_backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return retry_after
        if self._base_backoff_seconds <= 0:
            return 0.0
        exp = self._base_backoff_seconds * (2 ** attempt)
        jitter = random.uniform(0.0, min(1.0, self._base_backoff_seconds * 0.25))
        return min(60.0, exp + jitter)

    def extract(self, claim: Claim, pdf_bytes: bytes) -> ExtractedReceipt:
        url = f"{self._base_url}/models/{self._model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "application/pdf",
                                "data": base64.b64encode(pdf_bytes).decode("ascii"),
                            }
                        },
                        {"text": _build_user_prompt(claim)},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": RESPONSE_SCHEMA,
            },
        }

        client = self._get_client()
        last_error: str | None = None

        for attempt in range(self._max_retries + 1):
            self._wait_for_rate_slot()
            self._last_request_monotonic = time.monotonic()
            try:
                response = client.post(url, headers=headers, json=payload)
            except httpx.TransportError as exc:
                last_error = f"transport error: {exc}"
                if attempt >= self._max_retries:
                    break
                delay = self._compute_backoff(attempt, None)
                logger.warning(
                    "Claim %s transport failure (attempt %d/%d); retrying in %.2fs",
                    claim.id,
                    attempt + 1,
                    self._max_retries + 1,
                    delay,
                )
                self._sleep(delay)
                continue

            if response.status_code == 200:
                return _parse_gemini_response(response.json(), claim.id)

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"HTTP {response.status_code}"
                if attempt >= self._max_retries:
                    break
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                delay = self._compute_backoff(attempt, retry_after)
                logger.warning(
                    "Claim %s received HTTP %d (attempt %d/%d); retrying in %.2fs",
                    claim.id,
                    response.status_code,
                    attempt + 1,
                    self._max_retries + 1,
                    delay,
                )
                self._sleep(delay)
                continue

            if response.status_code in {401, 403}:
                raise FatalConfigError(
                    f"Gemini API authentication/permission failed with HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )

            raise ExtractorError(
                f"Gemini API rejected claim {claim.id} with HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )

        raise ExtractorError(
            f"Gemini API failed for claim {claim.id} after {self._max_retries + 1} "
            f"attempts ({last_error})."
        )


def _parse_gemini_response(body: dict[str, Any], claim_id: str) -> ExtractedReceipt:
    candidates = body.get("candidates")
    if not candidates or not isinstance(candidates, list):
        raise ExtractorError(f"Gemini response for claim {claim_id} contained no candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    text_chunks = [part.get("text", "") for part in parts if isinstance(part, dict) and part.get("text")]
    if not text_chunks:
        raise ExtractorError(f"Gemini response for claim {claim_id} contained no text payload.")
    raw_json = "".join(text_chunks).strip()
    try:
        return ExtractedReceipt.model_validate_json(raw_json)
    except Exception as exc:
        raise ExtractorError(
            f"Failed to validate structured extraction for claim {claim_id}: {exc}"
        ) from exc


class DiskCachedExtractor:
    """Caches validated ExtractedReceipt payloads on disk keyed by prompt + PDF + claim."""

    def __init__(self, inner: ReceiptExtractor, cache_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_hits: dict[str, bool] = {}

    def was_cache_hit(self, claim_id: str) -> bool:
        return self._cache_hits.get(claim_id, False)

    def _cache_path(self, claim: Claim, pdf_bytes: bytes) -> Path:
        pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()
        key_material = (
            f"{PROMPT_VERSION}|{claim.id}|{claim.amount_eur:.2f}|"
            f"{claim.description}|{pdf_hash}"
        )
        key_hash = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:24]
        return self._cache_dir / f"claim_{claim.id}_{key_hash}.json"

    def extract(self, claim: Claim, pdf_bytes: bytes) -> ExtractedReceipt:
        path = self._cache_path(claim, pdf_bytes)
        if path.is_file():
            try:
                receipt = ExtractedReceipt.model_validate_json(path.read_text(encoding="utf-8"))
                self._cache_hits[claim.id] = True
                logger.debug("Cache hit for claim %s (%s)", claim.id, path.name)
                return receipt
            except Exception as exc:
                logger.warning(
                    "Corrupt cache entry for claim %s (%s): %s; evicting and re-extracting",
                    claim.id,
                    path.name,
                    exc,
                )
                path.unlink(missing_ok=True)

        self._cache_hits[claim.id] = False
        receipt = self._inner.extract(claim, pdf_bytes)
        atomic_write_text(path, receipt.model_dump_json(indent=2))
        return receipt


class PlaceholderMockExtractor:
    """Emergency fallback used only when explicitly requested via --placeholder-mock."""

    def extract(self, claim: Claim, pdf_bytes: bytes) -> ExtractedReceipt:
        _ = pdf_bytes
        return ExtractedReceipt(
            vendor_name="Unknown (placeholder fallback)",
            document_number=None,
            document_date=claim.submitted_date,
            currency="EUR",
            total_amount=Decimal(claim.amount_eur),
            is_credit_note=claim.amount_eur < Decimal("0.00"),
            line_items=[],
            is_client_meal=False,
            client_name=None,
            business_purpose_status=BusinessPurposeStatus.CLEAR,
            anomaly_note="Placeholder fallback active; AI extraction was not executed.",
            is_unreadable=True,
        )
