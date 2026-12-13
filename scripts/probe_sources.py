"""Two-source probe (Adzuna + JSearch) saving sanitized raw JSON under .cache/."""

from collections import Counter
from collections.abc import Callable, Mapping
import json
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from scout.config import ScoutConfig
from scout.schemas import JobPosting
from scout.services.adzuna import (
    AdzunaClient,
    adapt_adzuna_job,
    validate_adzuna_payload,
)
from scout.services.cache import CREDENTIAL_PARAM_NAMES
from scout.services.http_utils import redact_secrets
from scout.services.jsearch import (
    JSearchClient,
    adapt_jsearch_job,
    validate_jsearch_payload,
)
from scout.services.usage import UsageLedger


def sanitize_raw_payload(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Recursively strip credential keys and redact secrets before saving JSON."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in CREDENTIAL_PARAM_NAMES:
                continue
            cleaned[str(key)] = sanitize_raw_payload(item, secrets)
        return cleaned
    if isinstance(value, list):
        return [sanitize_raw_payload(item, secrets) for item in value]
    if isinstance(value, str):
        return redact_secrets(value, secrets)
    return value


def _load_or_fetch(
    raw_path: Path,
    fetch_fn: Callable[[], dict[str, Any]],
    secrets: tuple[str, ...],
) -> tuple[dict[str, Any], bool]:
    if raw_path.exists():
        loaded = json.loads(raw_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return loaded, True

    payload = fetch_fn()
    sanitized = sanitize_raw_payload(payload, secrets)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps(sanitized, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return sanitized, False


def _extract_items(source: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    if source == "adzuna":
        validate_adzuna_payload(payload)
        raw_items = payload["results"]
    else:
        validate_jsearch_payload(payload)
        raw_items = payload["data"]["jobs"]
    return [item for item in raw_items if isinstance(item, dict)]


def _extract_total_matches(source: str, payload: dict[str, Any]) -> int | None:
    if source == "adzuna":
        raw_count = payload.get("count")
        if isinstance(raw_count, int) and not isinstance(raw_count, bool):
            return raw_count
        return None
    for container in (payload, payload.get("data")):
        if not isinstance(container, Mapping):
            continue
        for key in ("total_matches", "total", "total_jobs", "count"):
            value = container.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def _adapt_item(source: str, item: Mapping[str, Any]) -> JobPosting:
    if source == "adzuna":
        return adapt_adzuna_job(item, country="in")
    return adapt_jsearch_job(item)


def _has_verified_positive_salary(posting: JobPosting) -> bool:
    has_positive = (
        (posting.salary_min is not None and posting.salary_min > 0)
        or (posting.salary_max is not None and posting.salary_max > 0)
    )
    return has_positive and not posting.salary_is_predicted


def _is_salary_key(key: str) -> bool:
    lowered = key.lower()
    return "salary" in lowered or "compensation" in lowered or lowered == "currency"


def _summarize_source(source: str, payload: dict[str, Any], from_saved_file: bool) -> None:
    items = _extract_items(source, payload)
    total_matches = _extract_total_matches(source, payload)
    origin = "saved cache file" if from_saved_file else "live API call"

    print(f"\n=== {source.upper()} ({origin}) ===")
    print(f"Total matches reported: {total_matches if total_matches is not None else 'N/A'}")
    print(f"Items in page 1: {len(items)}")
    if not items:
        return

    all_fields = sorted({key for item in items for key in item.keys()})
    print(f"Field names ({len(all_fields)}): {all_fields}")

    desc_key = "description" if source == "adzuna" else "job_description"
    lengths = [len(str(item.get(desc_key) or "")) for item in items]
    avg_len = sum(lengths) / len(lengths)
    print(
        f"Description lengths: min={min(lengths)}, max={max(lengths)}, avg={avg_len:.1f}"
    )

    if source == "jsearch":
        publishers = Counter(str(item.get("job_publisher") or "Unknown") for item in items)
        print(f"Publishers: {dict(publishers.most_common())}")
    else:
        categories = Counter(
            str((item.get("category") or {}).get("label") or "Unknown")
            if isinstance(item.get("category"), dict)
            else "Unknown"
            for item in items
        )
        print(f"Categories: {dict(categories.most_common())}")

    salary_keys = sorted({key for item in items for key in item.keys() if _is_salary_key(key)})
    adapted = [_adapt_item(source, item) for item in items]
    with_salary = sum(1 for posting in adapted if _has_verified_positive_salary(posting))
    coverage_pct = (with_salary / len(items)) * 100.0
    print(f"Salary-related keys: {salary_keys}")
    print(f"Salary coverage (>0 and not predicted): {with_salary}/{len(items)} ({coverage_pct:.1f}%)")

    if source == "jsearch":
        distinct_periods = sorted(
            {
                str(item.get("job_salary_period")).strip()
                for item in items
                if isinstance(item.get("job_salary_period"), str)
                and str(item.get("job_salary_period")).strip()
            }
        )
        samples = [
            {
                "job_salary_string": item.get("job_salary_string"),
                "job_min_salary": item.get("job_min_salary"),
                "job_max_salary": item.get("job_max_salary"),
            }
            for item in items
            if any(
                item.get(field) not in (None, "")
                for field in ("job_salary_string", "job_min_salary", "job_max_salary")
            )
        ][:5]
        print(f"Distinct job_salary_period values: {distinct_periods}")
        print(f"Sample job_salary_string/min/max: {samples}")


def run_probe(
    *,
    config: ScoutConfig,
    adzuna_fetcher: Callable[[], dict[str, Any]],
    jsearch_fetcher: Callable[[], dict[str, Any]],
    secrets: tuple[str, ...] = (),
) -> dict[str, str]:
    """Run at most 1 live call per source, reading saved .cache files on reruns."""
    outcomes: dict[str, str] = {}
    targets = [
        ("adzuna", config.probe_cache_dir / "adzuna_raw.json", adzuna_fetcher),
        ("jsearch", config.probe_cache_dir / "jsearch_raw.json", jsearch_fetcher),
    ]

    for source, raw_path, fetcher in targets:
        try:
            payload, from_saved = _load_or_fetch(raw_path, fetcher, secrets)
            _summarize_source(source, payload, from_saved)
            outcomes[source] = "cached" if from_saved else "fetched"
        except Exception as exc:
            safe_error = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
            print(f"\n=== {source.upper()} (FAILED) ===")
            print(f"Error: {safe_error}")
            outcomes[source] = f"error: {safe_error}"

    return outcomes


def main() -> None:
    """Probe Adzuna and JSearch (max 1 live call each) for Data Analyst, Bangalore."""
    load_dotenv()
    app_id = os.getenv("ADZUNA_APP_ID", "")
    app_key = os.getenv("ADZUNA_APP_KEY", "")
    jsearch_key = os.getenv("JSEARCH_API_KEY", "")
    already_used = int(os.getenv("ADZUNA_ALREADY_USED", "0") or "0")

    config = ScoutConfig(
        max_api_calls=1,
        jsearch_max_credits_per_run=1,
        max_retries=0,
        max_timeout_retries=0,
        adzuna_already_used=already_used,
        results_per_page=20,
    )
    ledger = UsageLedger(config.usage_ledger_path)
    secrets = tuple(s for s in (app_id, app_key, jsearch_key) if s)

    def fetch_adzuna() -> dict[str, Any]:
        with AdzunaClient(
            app_id=app_id,
            app_key=app_key,
            config=config,
            usage_ledger=ledger,
        ) as client:
            return client.fetch_page_raw(
                country="in",
                what="Data Analyst",
                where="Bangalore",
                distance=config.default_search_radius_km,
                page=1,
            )

    def fetch_jsearch() -> dict[str, Any]:
        with JSearchClient(
            api_key=jsearch_key,
            config=config,
            usage_ledger=ledger,
        ) as client:
            return client.fetch_page_raw(
                query="Data Analyst in Bangalore",
                country="in",
            )

    run_probe(
        config=config,
        adzuna_fetcher=fetch_adzuna,
        jsearch_fetcher=fetch_jsearch,
        secrets=secrets,
    )


if __name__ == "__main__":
    main()
