"""Tests for business-day calendar adjustments (Phase P1)."""

from datetime import date, datetime

import pytest

from bond_engine.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    adjust_date,
    is_business_day,
    is_weekend,
)


def test_is_weekend_and_business_day() -> None:
    friday = date(2024, 5, 3)
    saturday = date(2024, 5, 4)
    sunday = date(2024, 5, 5)
    monday = date(2024, 5, 6)

    assert not is_weekend(friday)
    assert is_weekend(saturday)
    assert is_weekend(sunday)
    assert not is_weekend(monday)

    assert is_business_day(friday)
    assert not is_business_day(saturday)
    assert not is_business_day(sunday)
    assert is_business_day(monday)
    assert not is_business_day(monday, holidays=[monday])


@pytest.mark.parametrize(
    ("convention", "expected"),
    [
        (BusinessDayConvention.NONE, date(2024, 5, 4)),
        (BusinessDayConvention.FOLLOWING, date(2024, 5, 6)),
        (BusinessDayConvention.MODIFIED_FOLLOWING, date(2024, 5, 6)),
        (BusinessDayConvention.PRECEDING, date(2024, 5, 3)),
    ],
)
def test_weekend_adjustments_mid_month(
    convention: BusinessDayConvention,
    expected: date,
) -> None:
    saturday = date(2024, 5, 4)
    assert adjust_date(saturday, convention) == expected


def test_modified_following_crosses_month_end() -> None:
    # 2025-05-31 is Saturday; next business day is 2025-06-02 (next month).
    # MODIFIED_FOLLOWING must roll backward to Friday 2025-05-30.
    sat_month_end = date(2025, 5, 31)
    assert adjust_date(sat_month_end, BusinessDayConvention.FOLLOWING) == date(2025, 6, 2)
    assert adjust_date(sat_month_end, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)


def test_modified_following_crosses_year_end() -> None:
    # 2023-12-31 is Sunday; next business day is 2024-01-01 (next year/month).
    sun_year_end = date(2023, 12, 31)
    assert adjust_date(sun_year_end, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2023, 12, 29)


def test_holiday_stacking_across_weekend_and_month_end() -> None:
    # 2024-08-31 is Saturday. Suppose Friday 2024-08-30 and Monday 2024-09-02 are holidays.
    holidays = {date(2024, 8, 30), date(2024, 9, 2)}
    cal = HolidayCalendar.from_dates(holidays)

    assert cal.adjust(date(2024, 8, 31), "FOLLOWING") == date(2024, 9, 3)
    assert cal.adjust(date(2024, 8, 31), "PRECEDING") == date(2024, 8, 29)
    assert cal.adjust(date(2024, 8, 31), "MODIFIED_FOLLOWING") == date(2024, 8, 29)


def test_leap_day_holiday_handling() -> None:
    # 2024-02-29 is Thursday; if it's a holiday, MODIFIED_FOLLOWING rolls back to Feb 28
    # because Mar 1 is in the next month.
    hols = [date(2024, 2, 29)]
    assert adjust_date(date(2024, 2, 29), "FOLLOWING", hols) == date(2024, 3, 1)
    assert adjust_date(date(2024, 2, 29), "MODIFIED_FOLLOWING", hols) == date(2024, 2, 28)


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(TypeError, match="datetime.date"):
        adjust_date(datetime(2024, 1, 1, 9, 0), "FOLLOWING")
    with pytest.raises(ValueError, match="Unsupported business-day"):
        adjust_date(date(2024, 1, 1), "BAD_RULE")
