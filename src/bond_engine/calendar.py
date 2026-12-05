"""Business-day adjustment and holiday calendar rules."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum

_MAX_ADJUST_STEPS = 3660  # Guard against degenerate all-holiday calendars (~10 years)


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment conventions."""

    NONE = "NONE"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


def ensure_pure_date(value: date, label: str = "date") -> date:
    """Validate that a value is a plain datetime.date (not datetime.datetime)."""
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(f"{label} must be a datetime.date without time/timezone, got {type(value)}")
    return value


def normalize_holidays(holidays: Iterable[date] | None) -> frozenset[date]:
    """Convert an optional iterable of holiday dates into a validated frozenset."""
    if holidays is None:
        return frozenset()
    return frozenset(ensure_pure_date(h, "holiday") for h in holidays)


def normalize_business_day_convention(
    convention: BusinessDayConvention | str,
) -> BusinessDayConvention:
    """Parse and validate a business-day convention."""
    if isinstance(convention, BusinessDayConvention):
        return convention
    if not isinstance(convention, str):
        raise ValueError(f"Unsupported business-day convention: {convention!r}")
    key = convention.strip().upper().replace(" ", "_")
    try:
        return BusinessDayConvention(key)
    except ValueError as exc:
        raise ValueError(f"Unsupported business-day convention: {convention!r}") from exc


def is_weekend(d: date) -> bool:
    """Return True if date falls on Saturday (5) or Sunday (6)."""
    ensure_pure_date(d)
    return d.weekday() >= 5


def is_business_day(d: date, holidays: Iterable[date] | None = None) -> bool:
    """Return True if date is neither a weekend nor in the holiday set."""
    ensure_pure_date(d)
    holiday_set = holidays if isinstance(holidays, frozenset) else normalize_holidays(holidays)
    return not is_weekend(d) and d not in holiday_set


def _step_to_business_day(d: date, holiday_set: frozenset[date], step_days: int) -> date:
    """Move forward (+1) or backward (-1) until a business day is reached."""
    current = d
    delta = timedelta(days=step_days)
    for _ in range(_MAX_ADJUST_STEPS):
        if not is_weekend(current) and current not in holiday_set:
            return current
        current += delta
    raise ValueError(f"No business day found within {_MAX_ADJUST_STEPS} days of {d.isoformat()}")


def adjust_date(
    d: date,
    convention: BusinessDayConvention | str,
    holidays: Iterable[date] | None = None,
) -> date:
    """Adjust a date according to the given business-day convention and holiday set."""
    ensure_pure_date(d)
    conv = normalize_business_day_convention(convention)
    if conv is BusinessDayConvention.NONE:
        return d

    holiday_set = holidays if isinstance(holidays, frozenset) else normalize_holidays(holidays)
    if is_business_day(d, holiday_set):
        return d

    if conv is BusinessDayConvention.FOLLOWING:
        return _step_to_business_day(d, holiday_set, 1)

    if conv is BusinessDayConvention.PRECEDING:
        return _step_to_business_day(d, holiday_set, -1)

    # MODIFIED_FOLLOWING: move forward unless that crosses a calendar month boundary.
    candidate = _step_to_business_day(d, holiday_set, 1)
    if candidate.month != d.month or candidate.year != d.year:
        return _step_to_business_day(d, holiday_set, -1)
    return candidate


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Immutable weekend-plus-holiday calendar."""

    holidays: frozenset[date] = field(default_factory=frozenset)

    @classmethod
    def from_dates(cls, dates: Iterable[date] | None = None) -> HolidayCalendar:
        """Construct a HolidayCalendar from an optional iterable of dates."""
        return cls(holidays=normalize_holidays(dates))

    def is_business_day(self, d: date) -> bool:
        """Return True if date is a business day under this calendar."""
        return is_business_day(d, self.holidays)

    def adjust(self, d: date, convention: BusinessDayConvention | str) -> date:
        """Adjust date using this calendar and the specified convention."""
        return adjust_date(d, convention, self.holidays)
