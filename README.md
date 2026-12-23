# Expense Processing AI Pipeline

An automated expense review pipeline that processes `claims.csv` and attached PDF invoices/receipts under `documents/`, outputs category, EUR amount, decision (`APPROVED`, `REJECTED`, or `MANUAL_REVIEW`), and concise human-readable reasoning to `results.csv`.

## 1. Setup and Running

Requirements: Python 3.10+.

```bash
pip install -r requirements.txt
```

Set your Google AI Studio API key using an environment variable or a local `.env` file (copied from `.env.example`, never committed):

```bash
# Option A: environment variable (PowerShell)
$env:GEMINI_API_KEY="your_api_key_here"

# Option B: environment variable (bash/zsh)
export GEMINI_API_KEY="your_api_key_here"

# Option C: local .env file
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...
```

Run the pipeline:

```bash
python -m src.cli
```

Useful CLI options:

- `--claims claims.csv` (input claims table)
- `--documents-dir documents` (folder with PDF receipts/invoices)
- `--output results.csv` (output CSV path)
- `--cache-dir .cache` (local disk cache of validated LLM extractions)
- `--model gemini-flash-lite-latest` (model override)
- `--min-interval 4.5` (minimum seconds between uncached API calls)
- `--no-cache` (bypass `.cache/` and re-query the API)
- `--placeholder-mock` (emergency fallback if the external AI service is unavailable)

Run the offline test suite (no network calls, no API quota used):

```bash
pytest -v
```

## 2. AI Model Choice

The pipeline uses **Google Gemini `gemini-flash-lite-latest`** via the `generativelanguage.googleapis.com/v1beta` REST endpoint for three practical reasons:

1. **Native multimodal PDF input:** Sends each PDF directly as base64 `inline_data` (`application/pdf`), avoiding brittle separate OCR preprocessing.
2. **Structured JSON output:** Uses `responseMimeType: "application/json"` with a flat OpenAPI `responseSchema` at `temperature: 0.0`, returning typed extraction fields validated by Pydantic.
3. **Free-tier quota fit:** Approximately 15 requests per minute and 500 requests per day per Google Cloud project comfortably covers all 40 documents sequentially in roughly 3 minutes without paid billing.

Credentials are sent strictly in the `x-goog-api-key` HTTP header (never in URL query parameters), and process-wide log redaction scrubs API keys and emails across root and child loggers.

## 3. How the Pipeline Arrives at Its Results

The design follows a **Neuro-Symbolic / Functional Core, Imperative Shell** architecture: the LLM extracts structured facts from unstructured PDFs, while pure deterministic Python code executes arithmetic, cross-document state checks, and all 10 policy rules.

```text
claims.csv + documents/
        |
        +--> Duplicate Pre-Index (filename + SHA-256 content hash)
        |
        +--> DiskCachedExtractor (.cache/)
                 |  (cache miss: ~4.5s spacing + backoff on HTTP 429/503)
                 v
             Gemini Flash-Lite (inline PDF -> structured JSON schema)
                 |
                 v
             Semantic Duplicate Merge (vendor + document number + date + total)
                 |
                 v
             Pure Decimal Policy Engine (src/policy.py)
                 |
                 v
             results.csv + Post-Run Output Contract Check
```

### Module Structure

- `src/schemas.py`: Strict Pydantic domain models, `Decimal` EUR rounding (`ROUND_HALF_UP`), and enums enforcing exact category and decision names (`APPROVED`, `REJECTED`, `MANUAL_REVIEW`).
- `src/extractor.py`: `GeminiExtractor` with `x-goog-api-key` header auth, monotonic rate limiter (~13 RPM, below the 15 RPM cap), exponential backoff with jitter on `HTTP 429`/`500`/`502`/`503`/`504` and transport errors, `DiskCachedExtractor` for 0-call re-runs after policy edits, and an opt-in `PlaceholderMockExtractor` fallback.
- `src/duplicates.py`: Detects duplicate submissions outside single-document prompts by filename, raw PDF `SHA-256` hash (catching renamed identical PDFs), and normalized `(vendor, document_number, document_date, total_amount)` after extraction.
- `src/policy.py`: Pure function `evaluate_claim()` evaluating all 10 rules using `Decimal` arithmetic:
  1. Unreadable PDFs or non-EUR currencies abstain safely to `MANUAL_REVIEW`.
  2. Credit notes (negative amounts) route to `MANUAL_REVIEW` for refund reconciliation.
  3. Duplicate documents route to `MANUAL_REVIEW` citing conflicting claim IDs.
  4. Alcohol and personal items are `REJECTED`.
  5. Claim-vs-document amount mismatches are `REJECTED` (reporting the document EUR amount).
  6. Missing business purposes are `REJECTED`; doubtful anomalies (for example, late-night weekend taxi receipts claimed as business meetings) route to `MANUAL_REVIEW`.
  7. Accommodation exceeding 120.00 EUR/night (or missing night counts above 120.00 EUR) is `REJECTED` (or `MANUAL_REVIEW` when nights cannot be determined).
  8. Meals exceeding 30.00 EUR (or 80.00 EUR for client meals with a stated client name) are `REJECTED`.
  9. `equipment`, `software`, and `services` up to 200.00 EUR are `APPROVED`; over 200.00 EUR route to `MANUAL_REVIEW`.
  10. Multi-category invoices select the category with the largest absolute line-item total.
- `src/redaction.py`: Idempotent `logging.setLogRecordFactory()` wrapper scrubbing API keys and email addresses from all loggers.
- `src/cli.py`: Thin CLI entrypoint coordinating CSV I/O, caching, and pipeline execution.

### Why No Agent Queue Was Used

For 40 documents under a ~15 RPM free-tier limit, a sequential rate-paced loop completes in under 3 minutes and avoids burst collisions that trigger `HTTP 429` retry storms. Disk caching in `.cache/` makes policy iteration instantaneous without repeating API calls.

## 4. What I Would Improve With More Time

- **Async job queue and worker pool:** For thousands of claims on a paid tier with higher RPM limits, decouple ingestion from extraction using a durable queue, dead-letter queue, and idempotency keys.
- **Automated FX conversion:** Look up historical ECB exchange rates by invoice date for non-EUR receipts instead of routing every foreign-currency document to `MANUAL_REVIEW`.
- **Confidence-gated second pass:** Re-run low-confidence, handwritten, or high-value invoices with a stronger model or human-in-the-loop verification UI.
- **Audit persistence:** Store immutable extraction snapshots and reviewer override outcomes in a database to build a feedback dataset over time.

## 5. Bonus: Protecting Against Prompt and Model Regressions

To avoid mocks, flaky LLM assertions, and tautological tests, regression protection is split into two tiers:

1. **Tier 1: Fast Offline CI (every commit, 0 API calls)**
   - **Parametrized boundary tests (`tests/test_policy.py`):** Feed typed `Claim` and `ExtractedReceipt` structs directly into `evaluate_claim()` to test exact `<` vs `<=` edges (`30.00` vs `30.01`, `80.00` vs `80.01`, `240.00` vs `240.01` over 2 nights, `200.00` vs `200.01`, negative credit notes).
   - **Real dataset duplicate test (`tests/test_duplicates.py`):** Asserts `SHA-256` duplicate detection on the actual `claims.csv` and `documents/` files plus post-extraction invoice-number matching.
   - **Loopback TCP retry test (`tests/test_extractor_http.py`):** Runs a local `ThreadingHTTPServer` returning `429 -> 503 -> 200` to verify header-only auth, retry backoff, and disk caching over real TCP without patching SDK internals.
   - **Captured real JSON fixtures:** Save real raw Gemini JSON responses from tricky PDFs and replay them through validation and policy logic when refactoring parsers or rules.
   - **Post-run output contract test (`tests/test_results_contract.py`):** Validates `results.csv` against `claims.csv` (exact ID set, allowed enums, two-decimal formatting, reviewer check targets on `MANUAL_REVIEW`, and hard invariants preventing credit notes or duplicate hashes from being `APPROVED`).

2. **Tier 2: Gated `live_eval` Golden Set (on prompt or model changes)**
   - Maintain a curated set of 10 to 15 tricky PDFs with human-verified ground truth (`category`, `amount_eur`, `decision`).
   - Run an evaluation script against the candidate prompt/model version and assert structured contracts rather than exact wording of `reasoning`: exact match on `category`, `amount_eur` within `0.01`, a confusion matrix on `decision`, and a hard failure on any false approval (`REJECTED` or `MANUAL_REVIEW` predicted as `APPROVED`).
