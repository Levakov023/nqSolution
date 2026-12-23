# Expense Processing Pipeline

CLI tool that reads expense claims from `claims.csv` and PDF receipts from `documents/`, evaluates them against the company expense policy, and writes decisions to `results.csv`.

## Running the pipeline

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Set `GEMINI_API_KEY` either as an environment variable or in a `.env` file in the project root (see `.env.example`):

```bash
cp .env.example .env
# set GEMINI_API_KEY=... in .env

python -m src.cli
```

Run tests:

```bash
pytest
```

If the Gemini API is unavailable, `python -m src.cli --placeholder-mock` runs an offline placeholder pass and routes claims to `MANUAL_REVIEW`.

## Model choice

I used `gemini-flash-lite-latest` over the Gemini REST API. It accepts raw PDF files directly (avoiding a separate OCR step), supports schema-constrained JSON output, and its free tier (~15 requests/min, ~500 requests/day) easily covers 40 documents in one run.

## How results are produced

The LLM does not make the final approval decision directly. Instead, the work is split between extraction and deterministic rule evaluation:

1. `src/duplicates.py` hashes all PDFs (`SHA-256`) and filenames up front to catch duplicate documents even when submitted under different filenames, then merges vendor + document number matches after extraction.
2. `src/extractor.py` sends each PDF and its claim metadata to Gemini (`temperature=0`, strict JSON schema) to extract line items, categories, amounts, hotel nights, transport type, client names, alcohol/personal flags, and whether the business purpose is clear or questionable. Requests are spaced 4.5s apart to stay under 15 RPM, retry on `HTTP 429`/`503` with exponential backoff, fail fast on `HTTP 401`/`403`, and cache validated JSON atomically in `.cache/` (evicting corrupt entries automatically) so policy changes can be re-run without extra API calls.
3. `src/policy.py` runs all arithmetic and policy checks in Python using `Decimal`: picking the category with the largest line-item sum, checking claim-vs-document totals, rejecting alcohol, personal items, missing business purpose, and over-limit meals or hotel nights, and sending credit notes, duplicates, non-EUR documents, `> 200 EUR` equipment/software/services, and questionable claims (such as a 03:10 Saturday taxi claimed as a business meeting) to `MANUAL_REVIEW` with a short note on what to check. Each result records an explicit `PolicyRule` ID, and `results.csv` is written atomically via temp file + `fsync` + `os.replace`.
4. `src/cli.py` isolates single-document extraction failures to `MANUAL_REVIEW` while tripping a circuit breaker after 5 consecutive failures so an outage does not silently produce a broken output file. Pass `--audit-log audit.jsonl` to write a redacted per-claim lineage log (`pdf_sha256`, `prompt_version`, `model`, `cache_hit`, `rule`).

## Improvements with more time

- Put PDF extraction behind a persistent job queue and worker pool once running on a paid tier where parallel throughput helps instead of hitting free-tier `429` limits.
- Look up historical ECB exchange rates by invoice date so foreign-currency receipts can be converted automatically instead of going to manual review.
- Persist claims, raw extractions, and human reviewer overrides in a database to track audit history.
- Add a second-pass verification step for low-quality scans or high-value invoices.

## Bonus: protecting against regressions

- GitHub Actions (`.github/workflows/ci.yml`) runs `pytest` on every push and pull request with no mocks or live API calls: boundary tests on `src/policy.py`, Hypothesis property-based safety invariants (`tests/test_policy_properties.py`), `SHA-256` duplicate checks, local `http.server` retry, corrupt-cache, failure-isolation, and circuit-breaker tests, replay of captured Gemini JSON outputs in `tests/fixtures/`, `results.csv` contract checks, and the offline golden-set check in `tests/test_golden_eval.py`.
- `tests/golden_set.json` pins 14 edge-case claims with hand-verified labels (`category`, `amount_eur`, `decision`). When changing the prompt or model version, run `pytest -m live_eval` (or trigger `workflow_dispatch` with `run_live_eval=true` in GitHub Actions once `GEMINI_API_KEY` is set as a repo secret). It asserts exact `category`, `amount_eur` within `0.01`, and `decision`, fails on any false `APPROVED` result, and only checks basic structure on `reasoning` so minor wording shifts do not cause flaky failures.
