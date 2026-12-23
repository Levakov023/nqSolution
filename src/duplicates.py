"""Cross-document duplicate detection outside single-document LLM prompts."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.schemas import Claim, DuplicateInfo, ExtractedReceipt, quantize_eur


def compute_sha256(path: Path) -> str:
    """Return the hex-encoded SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sort_claim_ids(ids: set[str] | Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(set(ids), key=lambda cid: (0, int(cid)) if cid.isdigit() else (1, cid)))


def _record_group(
    groups: Mapping[object, list[str]],
    reason: str,
    others_by_id: dict[str, set[str]],
    reasons_by_id: dict[str, set[str]],
) -> None:
    for member_ids in groups.values():
        if len(member_ids) <= 1:
            continue
        unique_ids = set(member_ids)
        for cid in unique_ids:
            others_by_id[cid].update(unique_ids - {cid})
            reasons_by_id[cid].add(reason)


def build_file_duplicate_index(
    claims: Sequence[Claim],
    documents_dir: Path,
) -> dict[str, DuplicateInfo]:
    """Index duplicate submissions by PDF filename and raw SHA-256 content hash."""
    by_filename: dict[str, list[str]] = defaultdict(list)
    by_sha256: dict[str, list[str]] = defaultdict(list)

    for claim in claims:
        by_filename[claim.document.strip().lower()].append(claim.id)
        pdf_path = documents_dir / claim.document
        if pdf_path.is_file():
            by_sha256[compute_sha256(pdf_path)].append(claim.id)

    others_by_id: dict[str, set[str]] = defaultdict(set)
    reasons_by_id: dict[str, set[str]] = defaultdict(set)

    _record_group(by_filename, "same filename", others_by_id, reasons_by_id)
    _record_group(by_sha256, "identical file SHA-256", others_by_id, reasons_by_id)

    return {
        claim.id: DuplicateInfo(
            other_claim_ids=_sort_claim_ids(others_by_id[claim.id]),
            match_reasons=tuple(sorted(reasons_by_id[claim.id])),
        )
        for claim in claims
    }


def merge_semantic_duplicates(
    claims: Sequence[Claim],
    receipts: Mapping[str, ExtractedReceipt],
    base_index: Mapping[str, DuplicateInfo],
) -> dict[str, DuplicateInfo]:
    """Augment file-level duplicates with extracted vendor and invoice number matches."""
    by_invoice_key: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)

    for claim in claims:
        receipt = receipts.get(claim.id)
        if receipt is None or not receipt.document_number:
            continue
        doc_num = receipt.document_number.strip().lower()
        vendor = receipt.vendor_name.strip().lower()
        if not doc_num or not vendor:
            continue
        doc_date = (receipt.document_date or "").strip().lower()
        total = f"{quantize_eur(receipt.total_amount):.2f}"
        by_invoice_key[(vendor, doc_num, doc_date, total)].append(claim.id)

    others_by_id: dict[str, set[str]] = defaultdict(set)
    reasons_by_id: dict[str, set[str]] = defaultdict(set)

    for claim in claims:
        existing = base_index.get(claim.id)
        if existing is not None:
            others_by_id[claim.id].update(existing.other_claim_ids)
            reasons_by_id[claim.id].update(existing.match_reasons)

    _record_group(
        by_invoice_key,
        "matching invoice number and vendor",
        others_by_id,
        reasons_by_id,
    )

    return {
        claim.id: DuplicateInfo(
            other_claim_ids=_sort_claim_ids(others_by_id[claim.id]),
            match_reasons=tuple(sorted(reasons_by_id[claim.id])),
        )
        for claim in claims
    }
