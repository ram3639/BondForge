"""Tests for reference Decimal pricing and accrued interest (Phase P3)."""

from datetime import date, timedelta
from decimal import Decimal, localcontext

import pytest

from bond_engine.daycount import DECIMAL_CONTEXT, DayCountConvention, year_fraction
from bond_engine.models import AmortizationEntry, BondTermSheet
from bond_engine.pricing import accrued_interest, price_bond, price_bond_exact


def _bullet_sheet(**overrides: object) -> BondTermSheet:
    defaults: dict[str, object] = {
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.10"),
        "coupon_frequency": 1,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2027, 1, 15),
        "day_count": "ACT/ACT ICMA",
    }
    defaults.update(overrides)
    return BondTermSheet(**defaults)


class TestKnownVectors:
    """Textbook and hand-computed pricing test vectors."""

    def test_textbook_3y_10pct_annual_at_8pct(self) -> None:
        # PRD Section 9 textbook vector: 3-year 10% annual bond at 8% gives ~105.15
        # 10/1.08 + 10/1.08^2 + 110/1.08^3 = 105.1541937882217230605090687...
        sheet = _bullet_sheet()
        res = price_bond(sheet, Decimal("0.08"), date(2024, 1, 15))
        assert res.accrued_interest == Decimal("0.000000")
        assert res.dirty_price == Decimal("105.154194")
        assert res.clean_price == Decimal("105.154194")
        assert res.clean_per_100 == Decimal("105.154194")

    def test_hand_computed_semiannual_mid_period_with_accrued(self) -> None:
        # 2-year 6% semi-annual 30/360 US bond, issue 2024-01-15, mat 2026-01-15
        # Settlement 2024-04-15 -> 90/180 = 0.5 elapsed -> accrued = 1.5, w = 0.5
        # Yield = 8% -> periodic factor = 1.04
        sheet = _bullet_sheet(
            coupon_rate=Decimal("0.06"),
            coupon_frequency=2,
            maturity_date=date(2026, 1, 15),
            day_count="30/360 US",
        )
        res = price_bond_exact(sheet, Decimal("0.08"), date(2024, 4, 15))
        with localcontext(DECIMAL_CONTEXT):
            base = Decimal("1.04")
            expected_dirty = (
                Decimal("3") / (base ** Decimal("0.5"))
                + Decimal("3") / (base ** Decimal("1.5"))
                + Decimal("3") / (base ** Decimal("2.5"))
                + Decimal("103") / (base ** Decimal("3.5"))
            )
            expected_accrued = Decimal("1.5")
            expected_clean = expected_dirty - expected_accrued

        assert res.accrued_interest == expected_accrued
        assert res.dirty_price == expected_dirty
        assert res.clean_price == expected_clean


class TestInvariantsI1I4I7I8:
    """Explicit unit verification of invariants I1, I4, I7, I8."""

    @pytest.mark.parametrize("dc", list(DayCountConvention))
    @pytest.mark.parametrize("freq", [1, 2, 4, 12])
    def test_i1_par_bond_on_coupon_dates(self, dc: DayCountConvention, freq: int) -> None:
        sheet = _bullet_sheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            coupon_frequency=freq,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count=dc,
        )
        # Issue date and mid-life coupon date (2025-01-15 is a coupon date for all f in 1,2,4,12)
        for settle in (date(2024, 1, 15), date(2025, 1, 15)):
            res = price_bond(sheet, Decimal("0.06"), settle)
            assert res.accrued_interest == Decimal("0.000000")
            assert res.clean_price == Decimal("1000.000000")
            assert res.dirty_price == Decimal("1000.000000")
            assert res.clean_per_100 == Decimal("100.000000")

    @pytest.mark.parametrize(
        "y",
        [Decimal("-0.02"), Decimal("0"), Decimal("0.05"), Decimal("1.50")],
    )
    def test_i4_zero_coupon_closed_form(self, y: Decimal) -> None:
        sheet = _bullet_sheet(
            face_value=Decimal("1000"),
            redemption_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            coupon_frequency=2,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            day_count="ACT/365F",
        )
        settle = date(2024, 7, 2)
        res = price_bond_exact(sheet, y, settle)
        t = year_fraction(settle, sheet.maturity_date, "ACT/365F")
        with localcontext(DECIMAL_CONTEXT):
            expected = Decimal("1000") / ((Decimal("1") + y / Decimal("2")) ** (Decimal("2") * t))
        assert res.accrued_interest == Decimal("0")
        assert res.dirty_price == expected
        assert res.clean_price == expected

    def test_i7_and_i8_accrued_monotonic_and_ex_coupon(self) -> None:
        sheet = _bullet_sheet(
            coupon_rate=Decimal("0.08"),
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="ACT/ACT ICMA",
        )
        # Coupon date 2024-07-15: ex-coupon -> accrued == 0
        coupon_dt = date(2024, 7, 15)
        at_coupon = price_bond_exact(sheet, Decimal("0.05"), coupon_dt)
        assert at_coupon.accrued_interest == Decimal("0")
        assert at_coupon.dirty_price == at_coupon.clean_price

        # Day after coupon: accrued > 0 and rises monotonically through period
        prev_acc = Decimal("0")
        cur = coupon_dt + timedelta(days=1)
        while cur < date(2025, 1, 15):
            acc = accrued_interest(sheet, cur)
            assert acc > prev_acc
            prev_acc = acc
            cur += timedelta(days=14)

        # Day before maturity
        day_before_mat = sheet.maturity_date - timedelta(days=1)
        res_end = price_bond(sheet, Decimal("0.05"), day_before_mat)
        assert res_end.dirty_price == res_end.clean_price + res_end.accrued_interest
        assert res_end.accrued_interest > Decimal("3.9")


class TestEdgeCasesAndValidation:
    """Amortizing bonds, negative/high yields, business-day decoupled coupons, rejections."""

    def test_amortizing_bond_mid_life(self) -> None:
        sheet = _bullet_sheet(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.10"),
            coupon_frequency=1,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="30/360 US",
            amortization=[
                AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.5")),
                AmortizationEntry(date=date(2026, 1, 15), principal_fraction=Decimal("0.5")),
            ],
        )
        # Settle at 2025-01-15: first amortization (50) + first coupon (10) excluded!
        # Remaining: 50 principal + 5 coupon at 2026-01-15 = 55 total. At y=10%, dirty = 50.
        res = price_bond(sheet, Decimal("0.10"), date(2025, 1, 15))
        assert res.accrued_interest == Decimal("0.000000")
        assert res.dirty_price == Decimal("50.000000")
        assert res.clean_price == Decimal("50.000000")

    def test_unadjusted_coupon_date_vs_adjusted_payment_date(self) -> None:
        # 2025-06-15 is Sunday; settlement on unadjusted coupon date is still ex-coupon
        sheet = _bullet_sheet(
            coupon_rate=Decimal("0.06"),
            coupon_frequency=2,
            issue_date=date(2024, 12, 15),
            maturity_date=date(2026, 6, 15),
            day_count="ACT/ACT ICMA",
            business_day_convention="FOLLOWING",
        )
        res = price_bond(sheet, Decimal("0.06"), date(2025, 6, 15))
        assert res.accrued_interest == Decimal("0.000000")
        assert res.clean_price == Decimal("100.000000")

    def test_one_day_bond_pricing(self) -> None:
        sheet = _bullet_sheet(
            coupon_rate=Decimal("0.05"),
            coupon_frequency=2,
            issue_date=date(2024, 1, 30),
            maturity_date=date(2024, 1, 31),
            day_count="30/360 US",
        )
        res = price_bond(sheet, Decimal("0.05"), date(2024, 1, 30))
        assert res.dirty_price > Decimal("0")
        assert res.dirty_price == res.clean_price + res.accrued_interest

    def test_rejects_invalid_settlement_and_yield(self) -> None:
        sheet = _bullet_sheet(coupon_frequency=2)
        with pytest.raises(ValueError, match="before"):
            price_bond(sheet, Decimal("0.05"), date(2024, 1, 14))
        with pytest.raises(ValueError, match="strictly before"):
            price_bond(sheet, Decimal("0.05"), sheet.maturity_date)
        with pytest.raises(ValueError, match="strictly before"):
            price_bond(sheet, Decimal("0.05"), date(2028, 1, 1))
        with pytest.raises(ValueError, match="1 \\+ y/f"):
            price_bond(sheet, Decimal("-2.0"), date(2024, 1, 15))
        with pytest.raises(ValueError, match="finite"):
            price_bond(sheet, Decimal("NaN"), date(2024, 1, 15))
        with pytest.raises(TypeError, match="Decimal"):
            price_bond(sheet, 0.05, date(2024, 1, 15))  # type: ignore[arg-type]
