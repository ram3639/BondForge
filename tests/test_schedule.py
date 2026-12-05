"""Tests for cash-flow schedule generation and term sheet validation (Phase P2)."""

from datetime import date, datetime
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from bond_engine.daycount import DECIMAL_CONTEXT, year_fraction
from bond_engine.models import (
    AmortizationEntry,
    BondTermSheet,
    validate_settlement_date,
)
from bond_engine.schedule import generate_schedule


def _make_sheet(**overrides: object) -> BondTermSheet:
    defaults: dict[str, object] = {
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.06"),
        "coupon_frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2026, 1, 15),
        "day_count": "30/360 US",
    }
    defaults.update(overrides)
    return BondTermSheet(**defaults)


class TestRegularSchedules:
    """Standard bullet bonds across frequencies."""

    @pytest.mark.parametrize(
        ("freq", "expected_count"),
        [(1, 2), (2, 4), (4, 8), (12, 24)],
    )
    def test_frequencies_and_totals(self, freq: int, expected_count: int) -> None:
        sheet = _make_sheet(coupon_frequency=freq)
        sched = generate_schedule(sheet)

        assert len(sched.rows) == expected_count
        expected_coupon = Decimal("100") * Decimal("0.06") / Decimal(freq)
        for row in sched.rows[:-1]:
            assert row.coupon_amount == expected_coupon
            assert row.principal_amount == Decimal("0")
            assert row.total == expected_coupon
            assert row.outstanding_principal == Decimal("100")

        last = sched.rows[-1]
        assert last.coupon_amount == expected_coupon
        assert last.principal_amount == Decimal("100")
        assert last.total == expected_coupon + Decimal("100")
        assert last.outstanding_principal == Decimal("0")

        assert sched.total_principal == Decimal("100")
        assert sched.total_coupons == expected_coupon * expected_count
        assert sched.total_cash_flow == sched.total_coupons + sched.total_principal

    def test_zero_coupon_bond(self) -> None:
        sheet = _make_sheet(
            coupon_rate=Decimal("0"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            day_count="ACT/365F",
        )
        sched = generate_schedule(sheet)
        assert len(sched.rows) == 1
        row = sched.rows[0]
        assert row.accrual_start == date(2024, 1, 1)
        assert row.accrual_end == date(2029, 1, 1)
        assert row.coupon_amount == Decimal("0")
        assert row.principal_amount == Decimal("100")
        assert row.outstanding_principal == Decimal("0")

    def test_custom_redemption_value(self) -> None:
        sheet = _make_sheet(
            coupon_frequency=1,
            face_value=Decimal("1000"),
            redemption_value=Decimal("1050"),
        )
        sched = generate_schedule(sheet)
        assert sched.rows[0].coupon_amount == Decimal("60")
        assert sched.rows[0].outstanding_principal == Decimal("1000")
        assert sched.rows[1].principal_amount == Decimal("1050")
        assert sched.rows[1].outstanding_principal == Decimal("0")
        assert sched.total_principal == Decimal("1050")


class TestStubsAndEndOfMonth:
    """Short/long first coupons, EOM rolling, and extreme maturities."""

    def test_implicit_short_first_coupon(self) -> None:
        # Backward from 2026-01-15 semi-annually -> 2025-07-15, 2025-01-15, 2024-07-15, 2024-01-15
        # Issue date 2024-04-15 creates short first stub [2024-04-15, 2024-07-15) = 90/360 = 0.25 yr
        sheet = _make_sheet(issue_date=date(2024, 4, 15))
        sched = generate_schedule(sheet)

        assert len(sched.rows) == 4
        assert sched.rows[0].accrual_start == date(2024, 4, 15)
        assert sched.rows[0].accrual_end == date(2024, 7, 15)
        with localcontext(DECIMAL_CONTEXT):
            assert sched.rows[0].coupon_amount == Decimal("100") * Decimal("0.06") * Decimal("0.25")
        assert sched.rows[1].accrual_start == date(2024, 7, 15)
        assert sched.rows[1].coupon_amount == Decimal("3")

    def test_explicit_long_first_coupon_icma(self) -> None:
        # Issue 2023-11-01, first coupon 2024-07-15, maturity 2025-07-15, semi-annual ACT/ACT ICMA
        sheet = _make_sheet(
            issue_date=date(2023, 11, 1),
            first_coupon_date=date(2024, 7, 15),
            maturity_date=date(2025, 7, 15),
            day_count="ACT/ACT ICMA",
        )
        sched = generate_schedule(sheet)
        assert len(sched.rows) == 3
        assert sched.rows[0].accrual_start == date(2023, 11, 1)
        assert sched.rows[0].accrual_end == date(2024, 7, 15)

        expected_yf = year_fraction(
            date(2023, 11, 1),
            date(2024, 7, 15),
            "ACT/ACT ICMA",
            ref_period=(date(2024, 1, 15), date(2024, 7, 15)),
            frequency=2,
        )
        with localcontext(DECIMAL_CONTEXT):
            assert sched.rows[0].coupon_amount == Decimal("100") * Decimal("0.06") * expected_yf
        assert sched.rows[1].coupon_amount == Decimal("3")
        assert sched.rows[2].coupon_amount == Decimal("3")

    def test_misaligned_first_coupon_date(self) -> None:
        # Backward grid from 2026-01-15: 2025-07-15, 2025-01-15, 2024-07-15
        # first_coupon_date=2024-10-15 falls between 2024-07-15 and 2025-01-15
        sheet = _make_sheet(
            issue_date=date(2024, 4, 15),
            first_coupon_date=date(2024, 10, 15),
            maturity_date=date(2026, 1, 15),
        )
        sched = generate_schedule(sheet)
        assert [(r.accrual_start, r.accrual_end) for r in sched.rows] == [
            (date(2024, 4, 15), date(2024, 10, 15)),
            (date(2024, 10, 15), date(2025, 1, 15)),
            (date(2025, 1, 15), date(2025, 7, 15)),
            (date(2025, 7, 15), date(2026, 1, 15)),
        ]
        # Period 2 is a 3-month stub -> half of regular semi-annual coupon (1.5)
        assert sched.rows[1].coupon_amount == Decimal("1.5")

    def test_end_of_month_rule_feb_aug_leap_year(self) -> None:
        # Maturity 2025-02-28 with EOM=True rolls back to Aug 31 and Feb 29 (2024 leap year)
        sheet = _make_sheet(
            issue_date=date(2023, 8, 31),
            maturity_date=date(2025, 2, 28),
            end_of_month=True,
        )
        sched = generate_schedule(sheet)
        assert [(r.accrual_start, r.accrual_end) for r in sched.rows] == [
            (date(2023, 8, 31), date(2024, 2, 29)),
            (date(2024, 2, 29), date(2024, 8, 31)),
            (date(2024, 8, 31), date(2025, 2, 28)),
        ]
        for row in sched.rows:
            assert row.coupon_amount == Decimal("3")

    def test_end_of_month_false_keeps_28th(self) -> None:
        sheet = _make_sheet(
            issue_date=date(2023, 8, 28),
            maturity_date=date(2025, 2, 28),
            end_of_month=False,
        )
        sched = generate_schedule(sheet)
        assert [(r.accrual_start, r.accrual_end) for r in sched.rows] == [
            (date(2023, 8, 28), date(2024, 2, 28)),
            (date(2024, 2, 28), date(2024, 8, 28)),
            (date(2024, 8, 28), date(2025, 2, 28)),
        ]

    def test_one_day_and_hundred_year_maturities(self) -> None:
        one_day = _make_sheet(
            issue_date=date(2024, 5, 1),
            maturity_date=date(2024, 5, 2),
            day_count="ACT/365F",
        )
        s1 = generate_schedule(one_day)
        assert len(s1.rows) == 1
        with localcontext(DECIMAL_CONTEXT):
            assert s1.rows[0].coupon_amount == Decimal("100") * Decimal("0.06") / Decimal(365)

        century = _make_sheet(
            issue_date=date(2024, 1, 15),
            maturity_date=date(2124, 1, 15),
            coupon_frequency=1,
        )
        s100 = generate_schedule(century)
        assert len(s100.rows) == 100
        assert s100.total_principal == Decimal("100")


class TestBusinessDayAdjustmentAndAmortization:
    """Unadjusted accrual vs adjusted payment dates, and amortizing bonds."""

    def test_unadjusted_accrual_vs_adjusted_payment_dates(self) -> None:
        # 2024-06-30 is Sunday, 2024-12-31 is Tuesday (make it a user holiday),
        # 2025-06-30 is Monday, 2025-11-30 is Sunday (check MODIFIED_FOLLOWING month-end).
        sheet = _make_sheet(
            issue_date=date(2024, 5, 31),
            maturity_date=date(2025, 11, 30),
            end_of_month=True,
            business_day_convention="MODIFIED_FOLLOWING",
            holidays=[date(2024, 12, 31)],
        )
        sched = generate_schedule(sheet)
        assert len(sched.rows) == 3

        # Period 1: accrual ends Sun 2024-11-30 -> crosses month if following, rolls to Fri Nov 29
        assert sched.rows[0].accrual_end == date(2024, 11, 30)
        assert sched.rows[0].payment_date == date(2024, 11, 29)
        assert sched.rows[0].coupon_amount == Decimal("3")  # Unadjusted regular coupon!

        # Period 2: accrual ends Sat 2025-05-31 -> MODIFIED_FOLLOWING rolls to Fri May 30
        assert sched.rows[1].accrual_end == date(2025, 5, 31)
        assert sched.rows[1].payment_date == date(2025, 5, 30)
        assert sched.rows[1].coupon_amount == Decimal("3")

        # Period 3: accrual ends Sun 2025-11-30 -> MODIFIED_FOLLOWING rolls to Fri Nov 28
        assert sched.rows[2].accrual_end == date(2025, 11, 30)
        assert sched.rows[2].payment_date == date(2025, 11, 28)

    def test_amortizing_bond_aligned_with_coupons(self) -> None:
        sheet = _make_sheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.08"),
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            amortization=[
                AmortizationEntry(date=date(2024, 7, 15), principal_fraction=Decimal("0.25")),
                AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.25")),
                AmortizationEntry(date=date(2025, 7, 15), principal_fraction=Decimal("0.25")),
                AmortizationEntry(date=date(2026, 1, 15), principal_fraction=Decimal("0.25")),
            ],
        )
        sched = generate_schedule(sheet)
        assert len(sched.rows) == 4
        # Coupon = 4% semi-annual on prior outstanding balance: 40, 30, 20, 10
        assert [r.coupon_amount for r in sched.rows] == [
            Decimal("40"),
            Decimal("30"),
            Decimal("20"),
            Decimal("10"),
        ]
        assert [r.principal_amount for r in sched.rows] == [
            Decimal("250"),
            Decimal("250"),
            Decimal("250"),
            Decimal("250"),
        ]
        assert [r.outstanding_principal for r in sched.rows] == [
            Decimal("750"),
            Decimal("500"),
            Decimal("250"),
            Decimal("0"),
        ]
        assert sched.total_coupons == Decimal("100")
        assert sched.total_principal == Decimal("1000")

    def test_amortizing_bond_off_cycle_date_splits_period(self) -> None:
        sheet = _make_sheet(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.12"),
            coupon_frequency=1,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2025, 1, 15),
            day_count="30/360 US",
            amortization=[
                AmortizationEntry(date=date(2024, 7, 15), principal_fraction=Decimal("0.5")),
                AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.5")),
            ],
        )
        sched = generate_schedule(sheet)
        assert len(sched.rows) == 2
        # First half year on 100 @ 12% = 6; second half year on 50 @ 12% = 3
        assert sched.rows[0].coupon_amount == Decimal("6")
        assert sched.rows[0].principal_amount == Decimal("50")
        assert sched.rows[0].outstanding_principal == Decimal("50")
        assert sched.rows[1].coupon_amount == Decimal("3")
        assert sched.rows[1].principal_amount == Decimal("50")
        assert sched.rows[1].outstanding_principal == Decimal("0")


class TestTermSheetValidation:
    """FR-1 & Invariant I12 validation failures."""

    def test_rejects_maturity_on_or_before_issue(self) -> None:
        with pytest.raises(ValidationError, match="maturity_date"):
            _make_sheet(issue_date=date(2025, 1, 1), maturity_date=date(2025, 1, 1))
        with pytest.raises(ValidationError, match="maturity_date"):
            _make_sheet(issue_date=date(2025, 1, 2), maturity_date=date(2025, 1, 1))

    @pytest.mark.parametrize("bad_freq", [0, 3, 6, -2, True])
    def test_rejects_invalid_frequency(self, bad_freq: object) -> None:
        with pytest.raises(ValidationError, match="coupon_frequency"):
            _make_sheet(coupon_frequency=bad_freq)

    def test_rejects_negative_coupon_and_non_positive_face_or_redemption(self) -> None:
        with pytest.raises(ValidationError, match="coupon_rate"):
            _make_sheet(coupon_rate=Decimal("-0.01"))
        with pytest.raises(ValidationError, match="face_value"):
            _make_sheet(face_value=Decimal("0"))
        with pytest.raises(ValidationError, match="redemption_value"):
            _make_sheet(redemption_value=Decimal("-10"))

    def test_rejects_bad_amortization(self) -> None:
        with pytest.raises(ValidationError, match="sum to 1"):
            _make_sheet(
                amortization=[
                    AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.4")),
                    AmortizationEntry(date=date(2026, 1, 15), principal_fraction=Decimal("0.4")),
                ]
            )
        with pytest.raises(ValidationError, match="Duplicate amortization"):
            _make_sheet(
                amortization=[
                    AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.5")),
                    AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.5")),
                ]
            )
        with pytest.raises(ValidationError, match="issue_date < date <= maturity_date"):
            _make_sheet(
                amortization=[
                    AmortizationEntry(date=date(2024, 1, 15), principal_fraction=Decimal("1")),
                ]
            )

    def test_rejects_malformed_dates_and_non_finite_numbers(self) -> None:
        with pytest.raises(ValidationError):
            _make_sheet(issue_date="2024-02-30")
        with pytest.raises(ValidationError, match="time/timezone"):
            _make_sheet(issue_date="2024-01-15T00:00:00")
        with pytest.raises(ValidationError, match="datetime"):
            _make_sheet(issue_date=datetime(2024, 1, 15, 9, 0))
        with pytest.raises(ValidationError, match="Non-finite"):
            _make_sheet(coupon_rate=float("nan"))

    def test_settlement_date_validation(self) -> None:
        sheet = _make_sheet()
        assert validate_settlement_date(sheet, date(2024, 1, 15)) == date(2024, 1, 15)
        with pytest.raises(ValueError, match="before"):
            validate_settlement_date(sheet, date(2024, 1, 14))
        with pytest.raises(ValueError, match="strictly before"):
            validate_settlement_date(sheet, date(2026, 1, 15))
        with pytest.raises(ValueError, match="strictly before"):
            validate_settlement_date(sheet, date(2026, 2, 1))
