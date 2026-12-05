"""Day-count convention implementations using exact Decimal arithmetic."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import Enum

from bond_engine.calendar import ensure_pure_date

# Reference numerical policy (PRD Section 6): prec=34, ROUND_HALF_EVEN, no intermediate rounding.
DECIMAL_CONTEXT = Context(prec=34, rounding=ROUND_HALF_EVEN)

_ALLOWED_FREQUENCIES = frozenset({1, 2, 4, 12})


class DayCountConvention(str, Enum):
    """Supported market day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


_ALIASES: dict[str, DayCountConvention] = {
    "30/360 US": DayCountConvention.THIRTY_360_US,
    "30/360_US": DayCountConvention.THIRTY_360_US,
    "30/360": DayCountConvention.THIRTY_360_US,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "ACT/360": DayCountConvention.ACT_360,
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/365": DayCountConvention.ACT_365F,
    "ACT/ACT ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT_ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT_ICMA": DayCountConvention.ACT_ACT_ICMA,
}


def normalize_day_count(convention: DayCountConvention | str) -> DayCountConvention:
    """Parse and validate a day-count convention name."""
    if isinstance(convention, DayCountConvention):
        return convention
    if not isinstance(convention, str):
        raise ValueError(f"Unsupported day-count convention: {convention!r}")
    key = " ".join(convention.strip().upper().split())
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"Unsupported day-count convention: {convention!r}")


def _is_last_day_of_feb(d: date) -> bool:
    """Return True if d is February 28 (non-leap year) or February 29 (leap year)."""
    return d.month == 2 and d.day == std_calendar.monthrange(d.year, 2)[1]


def _is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == std_calendar.monthrange(d.year, d.month)[1]


def _validate_date_pair(start: date, end: date) -> None:
    """Validate that start and end are pure dates with start <= end."""
    ensure_pure_date(start, "start")
    ensure_pure_date(end, "end")
    if start > end:
        raise ValueError(
            f"start ({start.isoformat()}) must be on or before end ({end.isoformat()})"
        )


def _thirty_360_us_days(start: date, end: date) -> int:
    """Compute day count under 30/360 US (Bond Basis with Feb EOM rules)."""
    d1 = start.day
    d2 = end.day

    if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
        d2 = 30
    if _is_last_day_of_feb(start):
        d1 = 30
    if d2 == 31 and d1 in (30, 31):
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _thirty_e_360_days(start: date, end: date) -> int:
    """Compute day count under 30E/360 (Eurobond Basis)."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def days(start: date, end: date, convention: DayCountConvention | str) -> int:
    """Compute the day-count numerator between start and end for a convention."""
    _validate_date_pair(start, end)
    conv = normalize_day_count(convention)
    if start == end:
        return 0

    if conv is DayCountConvention.THIRTY_360_US:
        return _thirty_360_us_days(start, end)
    if conv is DayCountConvention.THIRTY_E_360:
        return _thirty_e_360_days(start, end)
    return (end - start).days


def _year_fraction_act_act_isda(start: date, end: date) -> Decimal:
    """Compute ACT/ACT ISDA year fraction by splitting across calendar years."""
    total = Decimal("0")
    for yr in range(start.year, end.year + 1):
        seg_start = max(start, date(yr, 1, 1))
        seg_end = min(end, date(yr + 1, 1, 1))
        seg_days = (seg_end - seg_start).days
        if seg_days > 0:
            denom = 366 if std_calendar.isleap(yr) else 365
            total += Decimal(seg_days) / Decimal(denom)
    return total


def _infer_icma_frequency(ref_start: date, ref_end: date) -> int:
    """Infer standard coupon frequency in {1, 2, 4, 12} from reference period length."""
    period_days = (ref_end - ref_start).days
    if period_days >= 270:
        return 1
    if period_days >= 135:
        return 2
    if period_days >= 60:
        return 4
    return 12


def _add_months_anchored(anchor: date, offset_months: int, preserve_eom: bool) -> date:
    """Add signed months to anchor date, clamping to month-end or preserving EOM."""
    total_months = anchor.year * 12 + (anchor.month - 1) + offset_months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    last_day = std_calendar.monthrange(target_year, target_month)[1]
    target_day = last_day if preserve_eom else min(anchor.day, last_day)
    return date(target_year, target_month, target_day)


def _year_fraction_act_act_icma(
    start: date,
    end: date,
    ref_period: tuple[date, date] | None,
    frequency: int | None,
) -> Decimal:
    """Compute ACT/ACT ICMA (Rule 251) year fraction."""
    if ref_period is None:
        raise ValueError("ACT/ACT ICMA requires ref_period=(ref_start, ref_end)")
    if len(ref_period) != 2:
        raise ValueError("ref_period must be a (ref_start, ref_end) 2-tuple")

    ref_start, ref_end = ref_period
    ensure_pure_date(ref_start, "ref_start")
    ensure_pure_date(ref_end, "ref_end")
    if ref_start >= ref_end:
        raise ValueError("ref_period must satisfy ref_start < ref_end")

    if frequency is not None:
        if frequency <= 0:
            raise ValueError(f"frequency must be positive, got {frequency}")
        freq = frequency
    else:
        freq = _infer_icma_frequency(ref_start, ref_end)

    # Single regular or caller-supplied period: fast exact path.
    if start >= ref_start and end <= ref_end:
        ref_days = (ref_end - ref_start).days
        return Decimal((end - start).days) / (Decimal(freq) * Decimal(ref_days))

    # Multi-period or long-stub ICMA: step notional regular periods anchored at ref_end.
    if freq not in _ALLOWED_FREQUENCIES:
        raise ValueError(
            f"Multi-period ACT/ACT ICMA requires frequency in {sorted(_ALLOWED_FREQUENCIES)}, "
            f"got {freq}"
        )

    step_months = 12 // freq
    preserve_eom = _is_end_of_month(ref_start) and _is_end_of_month(ref_end)
    anchor = ref_end

    # Walk backwards until cur_start <= start.
    end_idx = 0
    cur_end = ref_end
    cur_start = ref_start
    while cur_start > start:
        end_idx -= 1
        cur_end = cur_start
        cur_start = _add_months_anchored(anchor, (end_idx - 1) * step_months, preserve_eom)

    total = Decimal("0")
    while cur_start < end:
        overlap_start = max(start, cur_start)
        overlap_end = min(end, cur_end)
        if overlap_end > overlap_start:
            period_days = (cur_end - cur_start).days
            total += Decimal((overlap_end - overlap_start).days) / (
                Decimal(freq) * Decimal(period_days)
            )
        end_idx += 1
        cur_start = cur_end
        cur_end = _add_months_anchored(anchor, end_idx * step_months, preserve_eom)

    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    ref_period: tuple[date, date] | None = None,
    frequency: int | None = None,
) -> Decimal:
    """Compute the year fraction between start and end as a high-precision Decimal.

    Uses Decimal(prec=34, ROUND_HALF_EVEN) without intermediate rounding.
    """
    _validate_date_pair(start, end)
    conv = normalize_day_count(convention)

    if start == end:
        if conv is DayCountConvention.ACT_ACT_ICMA and ref_period is None:
            raise ValueError("ACT/ACT ICMA requires ref_period=(ref_start, ref_end)")
        return Decimal("0")

    with localcontext(DECIMAL_CONTEXT):
        if conv is DayCountConvention.THIRTY_360_US:
            return Decimal(_thirty_360_us_days(start, end)) / Decimal(360)
        if conv is DayCountConvention.THIRTY_E_360:
            return Decimal(_thirty_e_360_days(start, end)) / Decimal(360)
        if conv is DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)
        if conv is DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)
        if conv is DayCountConvention.ACT_ACT_ISDA:
            return _year_fraction_act_act_isda(start, end)
        return _year_fraction_act_act_icma(start, end, ref_period, frequency)
