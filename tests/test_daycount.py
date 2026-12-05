"""Tests for day-count conventions (Phase P1)."""

from datetime import date, datetime
from decimal import Decimal, localcontext

import pytest

from bond_engine.daycount import DECIMAL_CONTEXT, DayCountConvention, days, year_fraction


class TestThirty360US:
    """Hand-computed vectors and Feb/31st edge cases for 30/360 US."""

    @pytest.mark.parametrize(
        ("start", "end", "expected_days"),
        [
            # Standard intervals
            (date(2024, 1, 15), date(2024, 7, 15), 180),
            (date(2024, 1, 1), date(2025, 1, 1), 360),
            (date(2024, 5, 10), date(2024, 5, 10), 0),
            # 31st day rules
            (date(2023, 1, 31), date(2023, 3, 31), 60),  # d1=31->30, d2=31->30
            (date(2023, 1, 30), date(2023, 3, 31), 60),  # d1=30, d2=31->30
            (date(2023, 1, 29), date(2023, 3, 31), 62),  # d1=29, d2 stays 31!
            (date(2023, 1, 31), date(2023, 2, 28), 28),  # d1=31->30, d2=28 (start not Feb EOM)
            # Feb EOM rules (non-leap and leap)
            (date(2023, 2, 28), date(2023, 3, 31), 30),  # start Feb EOM -> d1=30, d2=31->30
            (date(2023, 2, 28), date(2023, 3, 15), 15),  # start Feb EOM -> d1=30, d2=15
            (date(2023, 2, 28), date(2024, 2, 29), 360),  # both Feb EOM -> d1=30, d2=30
            (date(2023, 2, 28), date(2024, 2, 28), 358),  # 2024-02-28 is NOT Feb EOM in leap year
            (date(2024, 2, 29), date(2024, 3, 31), 30),  # leap Feb EOM -> d1=30, d2=31->30
            (date(2024, 2, 29), date(2025, 2, 28), 360),  # both Feb EOM -> 360
            (date(2024, 2, 28), date(2024, 3, 31), 33),  # 2024-02-28 not EOM -> d1=28, d2=31
            (date(2024, 1, 31), date(2024, 2, 29), 29),  # start=Jan 31->30, end=Feb 29 stays 29
        ],
    )
    def test_known_vectors(self, start: date, end: date, expected_days: int) -> None:
        assert days(start, end, "30/360 US") == expected_days
        yf = year_fraction(start, end, DayCountConvention.THIRTY_360_US)
        assert isinstance(yf, Decimal)
        with localcontext(DECIMAL_CONTEXT):
            assert yf == Decimal(expected_days) / Decimal(360)


class TestThirtyE360:
    """Hand-computed vectors for 30E/360 (Eurobond)."""

    @pytest.mark.parametrize(
        ("start", "end", "expected_days"),
        [
            (date(2023, 1, 31), date(2023, 3, 31), 60),
            (date(2023, 1, 29), date(2023, 3, 31), 61),  # d2=31->30 regardless of d1
            (date(2023, 2, 28), date(2023, 3, 31), 32),  # no Feb EOM adjustment
            (date(2024, 2, 29), date(2024, 3, 31), 31),  # d1=29, d2=30
            (date(2023, 2, 28), date(2024, 2, 29), 361),
        ],
    )
    def test_known_vectors(self, start: date, end: date, expected_days: int) -> None:
        assert days(start, end, "30E/360") == expected_days
        with localcontext(DECIMAL_CONTEXT):
            assert year_fraction(start, end, "30E/360") == Decimal(expected_days) / Decimal(360)


class TestActualFixed:
    """Hand-computed vectors for ACT/360 and ACT/365F."""

    def test_act_360(self) -> None:
        start, end = date(2024, 1, 1), date(2024, 7, 1)  # 2024 is leap: 31+29+31+30+31+30 = 182
        assert days(start, end, "ACT/360") == 182
        with localcontext(DECIMAL_CONTEXT):
            assert year_fraction(start, end, "ACT/360") == Decimal(182) / Decimal(360)

    def test_act_365f(self) -> None:
        start, end = date(2024, 1, 1), date(2025, 1, 1)  # 366 actual days in 2024
        assert days(start, end, "ACT/365F") == 366
        with localcontext(DECIMAL_CONTEXT):
            assert year_fraction(start, end, "ACT/365F") == Decimal(366) / Decimal(365)


class TestActActISDA:
    """Hand-computed vectors for ACT/ACT ISDA."""

    def test_full_non_leap_year(self) -> None:
        assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), "ACT/ACT ISDA") == Decimal("1")

    def test_full_leap_year(self) -> None:
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT ISDA") == Decimal("1")

    def test_cross_year_leap_boundary(self) -> None:
        # 2023-12-01 to 2024-02-01: 31 days in 2023 (365) + 31 days in 2024 (366)
        start, end = date(2023, 12, 1), date(2024, 2, 1)
        assert days(start, end, "ACT/ACT ISDA") == 62
        with localcontext(DECIMAL_CONTEXT):
            expected = Decimal(31) / Decimal(365) + Decimal(31) / Decimal(366)
        assert year_fraction(start, end, "ACT/ACT ISDA") == expected

    def test_multi_year_spanning_leap_and_non_leap(self) -> None:
        # 2023-07-01 to 2025-07-01:
        # 2023: 184 / 365, 2024: 366 / 366 (=1), 2025: 181 / 365
        start, end = date(2023, 7, 1), date(2025, 7, 1)
        with localcontext(DECIMAL_CONTEXT):
            expected = Decimal(184) / Decimal(365) + Decimal(1) + Decimal(181) / Decimal(365)
        assert year_fraction(start, end, "ACT/ACT ISDA") == expected


class TestActActICMA:
    """Hand-computed vectors and stub cases for ACT/ACT ICMA."""

    def test_regular_semiannual_full_period(self) -> None:
        ref = (date(2024, 1, 15), date(2024, 7, 15))
        assert year_fraction(ref[0], ref[1], "ACT/ACT ICMA", ref_period=ref) == Decimal("0.5")

    def test_regular_semiannual_accrued_partial(self) -> None:
        # 2024-01-15 to 2024-07-15 has 182 days. 2024-01-15 to 2024-04-15 has 91 days.
        ref = (date(2024, 1, 15), date(2024, 7, 15))
        yf = year_fraction(date(2024, 1, 15), date(2024, 4, 15), "ACT/ACT ICMA", ref_period=ref)
        with localcontext(DECIMAL_CONTEXT):
            assert yf == Decimal(91) / (Decimal(2) * Decimal(182))
        assert yf == Decimal("0.25")

    def test_regular_quarterly_and_monthly(self) -> None:
        q_ref = (date(2024, 1, 15), date(2024, 4, 15))
        assert (
            year_fraction(q_ref[0], q_ref[1], "ACT/ACT ICMA", ref_period=q_ref)
            == Decimal("0.25")
        )

        m_ref = (date(2024, 2, 1), date(2024, 3, 1))
        yf = year_fraction(m_ref[0], m_ref[1], "ACT/ACT ICMA", ref_period=m_ref)
        with localcontext(DECIMAL_CONTEXT):
            assert yf == Decimal(1) / Decimal(12)

    def test_short_stub_with_explicit_frequency(self) -> None:
        # Short first coupon from 2024-03-01 to 2024-07-15 (136 days)
        # Notional semi-annual period: 2024-01-15 to 2024-07-15 (182 days)
        notional_ref = (date(2024, 1, 15), date(2024, 7, 15))
        yf = year_fraction(
            date(2024, 3, 1),
            date(2024, 7, 15),
            "ACT/ACT ICMA",
            ref_period=notional_ref,
            frequency=2,
        )
        with localcontext(DECIMAL_CONTEXT):
            assert yf == Decimal(136) / (Decimal(2) * Decimal(182))

    def test_long_stub_multi_period_backwards(self) -> None:
        # Long first coupon: 2023-11-01 to 2024-07-15
        # Notional semi-annual ref: (2024-01-15, 2024-07-15)
        # Period 1: (2023-07-15, 2024-01-15) = 184 days; overlap [2023-11-01, 2024-01-15) = 75 days
        # Period 2: (2024-01-15, 2024-07-15) = 182 days; overlap [2024-01-15, 2024-07-15) = 182 days
        notional_ref = (date(2024, 1, 15), date(2024, 7, 15))
        yf = year_fraction(
            date(2023, 11, 1),
            date(2024, 7, 15),
            "ACT/ACT ICMA",
            ref_period=notional_ref,
            frequency=2,
        )
        with localcontext(DECIMAL_CONTEXT):
            expected = Decimal(75) / (Decimal(2) * Decimal(184)) + Decimal("0.5")
        assert yf == expected

    def test_multi_period_forward_with_eom(self) -> None:
        # EOM semi-annual: ref (2024-02-29, 2024-08-31) -> next notional is (2024-08-31, 2025-02-28)
        ref = (date(2024, 2, 29), date(2024, 8, 31))
        yf = year_fraction(
            date(2024, 2, 29),
            date(2025, 2, 28),
            "ACT/ACT ICMA",
            ref_period=ref,
            frequency=2,
        )
        assert yf == Decimal("1")

    def test_missing_or_invalid_ref_period_rejected(self) -> None:
        with pytest.raises(ValueError, match="ref_period"):
            year_fraction(date(2024, 1, 15), date(2024, 4, 15), "ACT/ACT ICMA")
        with pytest.raises(ValueError, match="ref_period"):
            year_fraction(
                date(2024, 1, 15),
                date(2024, 1, 15),
                "ACT/ACT ICMA",
                ref_period=None,
            )
        with pytest.raises(ValueError, match="ref_start < ref_end"):
            year_fraction(
                date(2024, 1, 15),
                date(2024, 4, 15),
                "ACT/ACT ICMA",
                ref_period=(date(2024, 7, 15), date(2024, 1, 15)),
            )


class TestValidationAndPrecision:
    """Validation and numerical precision guarantees."""

    def test_start_after_end_rejected(self) -> None:
        with pytest.raises(ValueError, match="on or before"):
            days(date(2024, 2, 2), date(2024, 2, 1), "ACT/360")
        with pytest.raises(ValueError, match="on or before"):
            year_fraction(date(2024, 2, 2), date(2024, 2, 1), "ACT/365F")

    def test_datetime_rejected(self) -> None:
        dt = datetime(2024, 1, 1, 12, 0)
        with pytest.raises(TypeError, match="datetime.date"):
            days(dt, date(2024, 1, 2), "ACT/360")
        with pytest.raises(TypeError, match="datetime.date"):
            year_fraction(date(2024, 1, 1), dt, "ACT/360")

    def test_unknown_convention_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unsupported day-count"):
            days(date(2024, 1, 1), date(2024, 1, 2), "BUS/252")

    def test_full_decimal_precision_not_rounded_early(self) -> None:
        yf = year_fraction(date(2024, 1, 1), date(2024, 1, 2), "ACT/365F")
        # 1 / 365 has > 6 significant digits; must keep full 34-digit precision
        assert len(str(yf).split(".")[1]) > 20
