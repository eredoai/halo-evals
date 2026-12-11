"""Stable identifiers and the UTC clock shared by seeded domain and app state."""

from datetime import UTC, date, datetime, timedelta
from hashlib import sha256

_ANCHOR = datetime(2025, 4, 10, 9, 30, tzinfo=UTC)
_MAX_DAYS = (_ANCHOR.date() - date(1971, 1, 1)).days


def stable_id(seed: str, role: str) -> str:
    return sha256(f"{seed}\0{role}".encode()).hexdigest()[:16]


def scenario_time(seed: str, historical_days: int = 1) -> datetime:
    day_offset = int(stable_id(seed, "history"), 16) % max(historical_days, 1)
    return _ANCHOR - timedelta(days=min(day_offset, _MAX_DAYS))


def earliest_scenario_time(historical_days: int) -> datetime:
    """Earliest case clock against which shared historical events must be valid."""
    return _ANCHOR - timedelta(days=min(max(historical_days - 1, 0), _MAX_DAYS))
