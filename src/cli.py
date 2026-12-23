"""Command-line entrypoint for the expense processing pipeline."""

from __future__ import annotations

import argparse
import csv
import io
import logging
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from dotenv import dotenv_values

from src.duplicates import build_file_duplicate_index, merge_semantic_duplicates
from src.extractor import (
    DEFAULT_MODEL,
    DiskCachedExtractor,
    ExtractorError,
    GeminiExtractor,
    PlaceholderMockExtractor,
    ReceiptExtractor,
)
from src.policy import evaluate_claim
from src.redaction import install_log_redaction
from src.schemas import Claim, ClaimResult, ExtractedReceipt

OUTPUT_FIELDS = ("id", "category", "amount_eur", "decision", "reasoning")
logger = logging.getLogger(__name__)


def load_claims(csv_path: Path) -> list[Claim]:
    """Load and validate expense claims from claims.csv."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [Claim.model_validate(row) for row in reader]


def write_results(results: Sequence[ClaimResult], output_path: Path) -> None:
    """Write evaluated results to results.csv with the required column schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow(result.to_csv_dict())


def run_pipeline(
    claims_path: Path,
    documents_dir: Path,
    output_path: Path,
    extractor: ReceiptExtractor,
) -> list[ClaimResult]:
    """Execute duplicate pre-indexing, extraction, policy evaluation, and CSV export."""
    claims = load_claims(claims_path)
    file_dup_index = build_file_duplicate_index(claims, documents_dir)

    receipts: dict[str, ExtractedReceipt] = {}
    total = len(claims)
    for idx, claim in enumerate(claims, start=1):
        pdf_path = documents_dir / claim.document
        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"Document {claim.document!r} referenced by claim {claim.id} was not found in {documents_dir}."
            )
        logger.info("[%d/%d] Extracting claim %s (%s)", idx, total, claim.id, claim.document)
        receipts[claim.id] = extractor.extract(claim, pdf_path.read_bytes())

    dup_index = merge_semantic_duplicates(claims, receipts, file_dup_index)
    results = [
        evaluate_claim(claim, receipts[claim.id], dup_index.get(claim.id))
        for claim in claims
    ]
    write_results(results, output_path)
    return results


def _resolve_setting(name: str, env_file: Path, default: str | None = None) -> str | None:
    env_val = os.environ.get(name)
    if env_val and env_val.strip():
        return env_val.strip()
    if env_file.is_file():
        raw_text = env_file.read_text(encoding="utf-8-sig")
        file_values = dotenv_values(stream=io.StringIO(raw_text))
        file_val = file_values.get(name)
        if file_val and file_val.strip():
            return file_val.strip()
    return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process employee expense claims and PDF receipts into results.csv."
    )
    parser.add_argument("--claims", type=Path, default=Path("claims.csv"))
    parser.add_argument("--documents-dir", type=Path, default=Path("documents"))
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--min-interval", type=float, default=4.5)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--placeholder-mock",
        action="store_true",
        help="Use emergency placeholder extractor instead of calling Gemini API.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    install_log_redaction()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)

    base_extractor: ReceiptExtractor
    gemini_client: GeminiExtractor | None = None

    if args.placeholder_mock:
        logger.warning("Running with --placeholder-mock; no live AI calls will be made.")
        base_extractor = PlaceholderMockExtractor()
    else:
        api_key = _resolve_setting("GEMINI_API_KEY", args.env_file)
        if not api_key:
            logger.error(
                "GEMINI_API_KEY is not set. Export it in your environment or add it to %s.",
                args.env_file,
            )
            return 2
        model = args.model or _resolve_setting("GEMINI_MODEL", args.env_file, DEFAULT_MODEL) or DEFAULT_MODEL
        gemini_client = GeminiExtractor(
            api_key=api_key,
            model=model,
            min_interval_seconds=args.min_interval,
        )
        base_extractor = gemini_client

    extractor: ReceiptExtractor = (
        base_extractor if args.no_cache else DiskCachedExtractor(base_extractor, args.cache_dir)
    )

    try:
        results = run_pipeline(args.claims, args.documents_dir, args.output, extractor)
    except (ExtractorError, FileNotFoundError, ValueError) as exc:
        logger.error("Pipeline failed: %s", exc)
        return 1
    finally:
        if gemini_client is not None:
            gemini_client.close()

    counts = Counter(r.decision.value for r in results)
    logger.info(
        "Wrote %d rows to %s (APPROVED=%d, REJECTED=%d, MANUAL_REVIEW=%d)",
        len(results),
        args.output,
        counts.get("APPROVED", 0),
        counts.get("REJECTED", 0),
        counts.get("MANUAL_REVIEW", 0),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
