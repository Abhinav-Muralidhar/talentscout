"""Persistent monthly and per-minute API usage ledger."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any


class UsageLimitError(Exception):
    """Raised when a configured monthly or per-minute source limit is reached."""


@dataclass(frozen=True)
class SourceQuota:
    """Quota rules for a single job source."""

    monthly_limit: int
    per_minute_limit: int | None = None
    already_used: int = 0


class UsageLedger:
    """JSON-backed tracker for monthly quotas and sliding 60s rate limits."""

    def __init__(
        self,
        path: Path,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._path = Path(path)
        self._clock = clock

    def _month_key(self, timestamp: float) -> str:
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m")

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, data: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    def _source_entry(
        self, data: dict[str, Any], month: str, source: str
    ) -> dict[str, Any]:
        months = data.setdefault("months", {})
        month_bucket = months.setdefault(month, {})
        entry = month_bucket.setdefault(
            source,
            {"external_used": 0, "app_calls": 0, "recent_timestamps": []},
        )
        if not isinstance(entry.get("external_used"), int):
            entry["external_used"] = 0
        if not isinstance(entry.get("app_calls"), int):
            entry["app_calls"] = 0
        if not isinstance(entry.get("recent_timestamps"), list):
            entry["recent_timestamps"] = []
        return entry

    def _prune_minute_window(
        self, timestamps: list[Any], now: float
    ) -> list[float]:
        cutoff = now - 60.0
        return [
            float(ts)
            for ts in timestamps
            if isinstance(ts, (int, float)) and float(ts) > cutoff
        ]

    def get_monthly_used(self, source: str, already_used: int = 0) -> int:
        """Return total monthly units used for a source in the current UTC month."""
        now = self._clock()
        month = self._month_key(now)
        data = self._load()
        entry = self._source_entry(data, month, source)
        effective_external = max(entry["external_used"], max(0, already_used))
        return effective_external + entry["app_calls"]

    def check_and_record(
        self,
        source: str,
        quota: SourceQuota,
        units: int = 1,
    ) -> int:
        """Verify monthly and per-minute quotas, then persist the consumed units."""
        if units < 1:
            raise ValueError("Usage units must be >= 1.")

        now = self._clock()
        month = self._month_key(now)
        data = self._load()
        entry = self._source_entry(data, month, source)

        recent = self._prune_minute_window(entry["recent_timestamps"], now)
        effective_external = max(entry["external_used"], max(0, quota.already_used))
        monthly_used = effective_external + entry["app_calls"]

        if monthly_used + units > quota.monthly_limit:
            raise UsageLimitError(
                f"{source} monthly quota reached ({monthly_used}/{quota.monthly_limit})."
            )

        if quota.per_minute_limit is not None and len(recent) + units > quota.per_minute_limit:
            raise UsageLimitError(
                f"{source} per-minute rate limit reached ({len(recent)}/{quota.per_minute_limit})."
            )

        entry["external_used"] = effective_external
        entry["app_calls"] += units
        recent.extend([now] * units)
        entry["recent_timestamps"] = recent
        self._save(data)
        return monthly_used + units
