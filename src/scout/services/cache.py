"""Credential-safe JSON file cache for Adzuna responses."""

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

CREDENTIAL_PARAM_NAMES: frozenset[str] = frozenset(
    {"app_id", "app_key", "x-api-key", "api_key", "apikey"}
)


def sanitize_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return sorted query parameters with credentials and None values removed."""
    cleaned: dict[str, Any] = {}
    for key in sorted(params):
        if key.lower() in CREDENTIAL_PARAM_NAMES:
            continue
        value = params[key]
        if value is not None:
            cleaned[key] = value
    return cleaned


def build_cache_key(endpoint: str, params: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 cache key excluding credentials."""
    canonical = json.dumps(
        {"endpoint": endpoint, "params": sanitize_params(params)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FileCache:
    """Simple TTL-aware JSON file cache."""

    def __init__(
        self,
        cache_dir: Path,
        ttl_seconds: int = 86_400,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    def _path_for(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached payload if present and unexpired, else None."""
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        created_at = raw.get("created_at")
        payload = raw.get("payload")
        if not isinstance(created_at, (int, float)) or not isinstance(payload, dict):
            return None
        if self._clock() - created_at > self._ttl_seconds:
            return None
        return payload

    def set(self, key: str, payload: dict[str, Any]) -> Path:
        """Persist payload JSON with a creation timestamp."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._path_for(key)
        envelope = {
            "created_at": self._clock(),
            "payload": payload,
        }
        path.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf-8")
        return path
