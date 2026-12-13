"""Configuration constants and runtime settings for Talent Market Scout."""

from dataclasses import dataclass
from pathlib import Path

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_DEFAULT_SALARY_PERIOD = "annual"

JSEARCH_BASE_URL = "https://api.openwebninja.com/jsearch"
JSEARCH_SEARCH_ENDPOINT = "/search-v2"
JSEARCH_ALLOWED_DATE_POSTED: frozenset[str] = frozenset(
    {"all", "today", "3days", "week", "month"}
)

SUPPORTED_COUNTRIES: frozenset[str] = frozenset(
    {
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "de",
        "es",
        "fr",
        "gb",
        "in",
        "it",
        "mx",
        "nl",
        "nz",
        "pl",
        "sg",
        "us",
        "za",
    }
)

COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class ScoutConfig:
    """Immutable settings for HTTP calls, quotas, caching, search, and thresholds."""

    request_timeout_seconds: float = 10.0
    max_retries: int = 3
    max_timeout_retries: int = 1
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0
    default_search_radius_km: int = 50
    results_per_page: int = 50
    max_pages_per_query: int = 3
    max_api_calls: int = 25
    adzuna_max_calls_per_run: int = 3
    adzuna_monthly_limit: int = 25
    adzuna_per_minute_limit: int = 5
    adzuna_already_used: int = 0
    jsearch_max_pages_per_search: int = 2
    jsearch_max_credits_per_run: int = 5
    jsearch_monthly_limit: int = 200
    cache_dir: Path = Path(".cache/adzuna")
    jsearch_cache_dir: Path = Path(".cache/jsearch")
    probe_cache_dir: Path = Path(".cache/probe")
    usage_ledger_path: Path = Path(".cache/usage_ledger.json")
    cache_ttl_seconds: int = 86_400
    source_order: tuple[str, ...] = ("adzuna", "jsearch")
    llm_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"
    llm_timeout_seconds: float = 20.0
    llm_max_retries: int = 1
    max_clarify_rounds: int = 2
    min_relevant_postings: int = 20
    max_broaden_attempts: int = 2
    initial_max_days_old: int = 30
    broadened_max_days_old: int = 90
    min_description_length: int = 40
    adzuna_snippet_max_length: int = 500
    max_description_chars_for_llm: int = 6000
    skill_batch_size: int = 10
    skill_max_concurrency: int = 3
    outlook_min_evidenced_postings: int = 10
    outlook_stale_days: int = 21
    outlook_stale_share_threshold: float = 0.50
    outlook_competitive_total_matches: int = 300
    outlook_competitive_employers: int = 15
    output_dir: Path = Path("outputs")
    min_sample_postings: int = 10
