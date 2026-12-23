"""Post-run output contract test executed against the real results.csv."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

from src.cli import OUTPUT_FIELDS, load_claims
from src.duplicates import build_file_duplicate_index

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "results.csv"
ALLOWED_CATEGORIES = {
    "meal",
    "transport",
    "accommodation",
    "equipment",
    "software",
    "services",
    "other",
}
ALLOWED_DECISIONS = {"APPROVED", "REJECTED", "MANUAL_REVIEW"}
AMOUNT_PATTERN = re.compile(r"^-?\d+\.\d{2}$")


def test_results_csv_contract() -> None:
    if not RESULTS_PATH.is_file():
        pytest.skip("results.csv not generated yet")

    claims = load_claims(REPO_ROOT / "claims.csv")
    dup_index = build_file_duplicate_index(claims, REPO_ROOT / "documents")

    with RESULTS_PATH.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == OUTPUT_FIELDS
        rows = list(reader)

    assert len(rows) == len(claims)
    assert [row["id"] for row in rows] == [claim.id for claim in claims]

    claims_by_id = {claim.id: claim for claim in claims}
    for row in rows:
        cid = row["id"]
        assert row["category"] in ALLOWED_CATEGORIES, f"Bad category for claim {cid}"
        assert row["decision"] in ALLOWED_DECISIONS, f"Bad decision for claim {cid}"
        assert AMOUNT_PATTERN.match(row["amount_eur"]), (
            f"Bad amount format for claim {cid}: {row['amount_eur']!r}"
        )
        reasoning = row["reasoning"].strip()
        assert reasoning, f"Empty reasoning for claim {cid}"
        assert "\u2014" not in reasoning, f"Em dash found in reasoning for claim {cid}"
        if row["decision"] == "MANUAL_REVIEW":
            assert any(
                keyword in reasoning.lower()
                for keyword in ("check", "verify", "confirm", "reconcile")
            ), f"MANUAL_REVIEW reasoning lacks reviewer instruction for claim {cid}"

        if row["amount_eur"].startswith("-") or claims_by_id[cid].amount_eur < 0:
            assert row["decision"] == "MANUAL_REVIEW", (
                f"Negative credit note claim {cid} must be MANUAL_REVIEW"
            )

        if dup_index[cid].is_duplicate:
            assert row["decision"] == "MANUAL_REVIEW", (
                f"Duplicate document claim {cid} must be MANUAL_REVIEW"
            )
