"""Shared credential-safe HTTP logging, redaction, parsing, and retry helpers."""

from collections.abc import Callable, Mapping, Sequence
import logging
import re
from typing import Any

import httpx

from scout.config import RETRYABLE_STATUS_CODES

_CREDENTIAL_QUERY_RE = re.compile(
    r"((?:app_id|app_key|x-api-key|api_key)=)([^&\s'\"]+)",
    re.IGNORECASE,
)


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Mask credential parameters and explicit secret values in text."""
    redacted = _CREDENTIAL_QUERY_RE.sub(r"\1***", text)
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "***")
    return redacted


def parse_positive_salary(value: Any) -> float | None:
    """Parse a numeric salary value, converting <= 0 or invalid values to None."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed <= 0:
        return None
    return parsed


class CredentialRedactionFilter(logging.Filter):
    """Logging filter that strips API keys from httpx/httpcore logs."""

    def __init__(self, secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def add_secrets(self, secrets: Sequence[str]) -> None:
        combined = set(self._secrets)
        combined.update(s for s in secrets if s)
        self._secrets = tuple(combined)

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        record.msg = redact_secrets(message, self._secrets)
        record.args = ()
        return True


_HTTP_REDACTION_FILTER = CredentialRedactionFilter()


def install_http_log_redaction(secrets: Sequence[str] = ()) -> None:
    """Attach the credential redaction filter to httpx and httpcore loggers."""
    _HTTP_REDACTION_FILTER.add_secrets(secrets)
    for logger_name in ("httpx", "httpcore"):
        target_logger = logging.getLogger(logger_name)
        if _HTTP_REDACTION_FILTER not in target_logger.filters:
            target_logger.addFilter(_HTTP_REDACTION_FILTER)


def compute_backoff_delay(
    attempt: int,
    base_seconds: float,
    max_seconds: float,
    response: httpx.Response | None = None,
) -> float:
    """Compute retry delay respecting numeric Retry-After headers when present."""
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed >= 0:
                    return min(parsed, max_seconds)
            except ValueError:
                pass
    return min(base_seconds * (2**attempt), max_seconds)


def execute_get_json(
    *,
    http_client: httpx.Client,
    endpoint: str,
    params: Mapping[str, Any],
    headers: Mapping[str, str] | None,
    secrets: Sequence[str],
    max_retries: int,
    max_timeout_retries: int,
    backoff_base_seconds: float,
    backoff_max_seconds: float,
    sleep_fn: Callable[[float], None],
    before_attempt: Callable[[], None],
    on_timeout: Callable[[str], Exception],
    on_transport_error: Callable[[str], Exception],
    on_invalid_json: Callable[[str], Exception],
    on_status_error: Callable[[httpx.Response, str], Exception],
    validate_payload: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute GET with quota hooks, 1 timeout retry, and 429/5xx backoff."""
    status_retries_used = 0
    timeout_retries_used = 0
    backoff_attempt = 0

    while True:
        before_attempt()

        try:
            response = http_client.get(endpoint, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            if timeout_retries_used < max_timeout_retries:
                timeout_retries_used += 1
                sleep_fn(
                    compute_backoff_delay(
                        backoff_attempt,
                        backoff_base_seconds,
                        backoff_max_seconds,
                    )
                )
                backoff_attempt += 1
                continue
            safe_detail = redact_secrets(str(exc), secrets)
            raise on_timeout(safe_detail) from None
        except httpx.HTTPError as exc:
            safe_detail = redact_secrets(str(exc), secrets)
            raise on_transport_error(safe_detail) from None

        if response.status_code == 200:
            try:
                data = response.json()
            except ValueError:
                raise on_invalid_json(
                    f"Invalid JSON payload returned by {endpoint}."
                ) from None
            if not isinstance(data, dict):
                raise on_invalid_json(
                    f"Non-object JSON payload returned by {endpoint}."
                )
            if validate_payload is not None:
                validate_payload(data)
            return data

        if (
            response.status_code in RETRYABLE_STATUS_CODES
            and status_retries_used < max_retries
        ):
            sleep_fn(
                compute_backoff_delay(
                    backoff_attempt,
                    backoff_base_seconds,
                    backoff_max_seconds,
                    response,
                )
            )
            status_retries_used += 1
            backoff_attempt += 1
            continue

        raise on_status_error(response, endpoint)
