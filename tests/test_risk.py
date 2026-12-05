"""Tests for analytic bond risk metrics and finite-difference verification (Phase P4)."""

from datetime import date
from decimal import Decimal, localcontext

import pytest

from bond_engine.daycount import DECIMAL_CONTEXT, year_fraction
from bond_engine.models import BondTermSheet
from bond_engine.pricing import price_bond_exact
from bond_engine.risk import compute_risk, compute_risk_exact


def _sheet(**overrides: object) -> BondTermSheet:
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


def test_hand_computed_3y_10pct_annual_at_8pct() -> None:
    sheet = _sheet()
    y = Decimal("0.08")
    settle = date(2024, 1, 15)
    risk = compute_risk_exact(sheet, y, settle)

    with localcontext(DECIMAL_CONTEXT):
        pv1 = Decimal("10") / Decimal("1.08")
        pv2 = Decimal("10") / (Decimal("1.08") ** 2)
        pv3 = Decimal("110") / (Decimal("1.08") ** 3)
        dirty = pv1 + pv2 + pv3
        d_mac = (pv1 * 1 + pv2 * 2 + pv3 * 3) / dirty
        d_mod = d_mac / Decimal("1.08")
        dv01 = d_mod * dirty * Decimal("0.0001")
        conv = (
            pv1 * 1 * 2 + pv2 * 2 * 3 + pv3 * 3 * 4
        ) / (dirty * (Decimal("1.08") ** 2))

    assert risk.dirty_price == dirty
    assert risk.macaulay_duration == d_mac
    assert risk.modified_duration == d_mod
    assert risk.dv01 == dv01
    assert risk.convexity == conv


def test_zero_coupon_duration_equals_time_to_maturity() -> None:
    sheet = _sheet(
        coupon_rate=Decimal("0"),
        coupon_frequency=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count="ACT/365F",
    )
    settle = date(2024, 7, 2)
    y = Decimal("0.06")
    t = year_fraction(settle, sheet.maturity_date, "ACT/365F")
    risk = compute_risk_exact(sheet, y, settle)

    with localcontext(DECIMAL_CONTEXT):
        expected_mod = t / (Decimal("1") + y / Decimal("2"))
        expected_conv = t * (t + Decimal("0.5")) / ((Decimal("1") + y / Decimal("2")) ** 2)

    assert abs(risk.macaulay_duration - t) <= Decimal("1e-30")
    assert abs(risk.modified_duration - expected_mod) <= Decimal("1e-30")
    assert abs(risk.convexity - expected_conv) <= Decimal("1e-30")


@pytest.mark.parametrize(
    ("freq", "y", "settle"),
    [
        (1, Decimal("0.05"), date(2024, 1, 15)),
        (2, Decimal("0.07"), date(2024, 4, 15)),
        (4, Decimal("-0.01"), date(2024, 9, 1)),
        (12, Decimal("0.12"), date(2025, 2, 1)),
    ],
)
def test_i9_analytic_matches_bump_and_reprice(
    freq: int,
    y: Decimal,
    settle: date,
) -> None:
    sheet = _sheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        coupon_frequency=freq,
        maturity_date=date(2030, 1, 15),
        day_count="30/360 US",
    )
    risk = compute_risk_exact(sheet, y, settle)
    assert risk.convexity > Decimal("0")
    with localcontext(DECIMAL_CONTEXT):
        assert risk.dv01 == risk.dv01_per_100 * Decimal("10")

    dy = Decimal("1e-6")
    bp = Decimal("0.0001")
    with localcontext(DECIMAL_CONTEXT):
        p_0 = price_bond_exact(sheet, y, settle).dirty_price
        p_up = price_bond_exact(sheet, y + dy, settle).dirty_price
        p_dn = price_bond_exact(sheet, y - dy, settle).dirty_price

        fd_mod = -(p_up - p_dn) / (Decimal("2") * dy * p_0)
        fd_conv = (p_up - Decimal("2") * p_0 + p_dn) / (p_0 * dy * dy)

        p_bp_up = price_bond_exact(sheet, y + bp, settle).dirty_price
        p_bp_dn = price_bond_exact(sheet, y - bp, settle).dirty_price
        fd_dv01 = (p_bp_dn - p_bp_up) / Decimal("2")

    assert abs(risk.modified_duration - fd_mod) <= Decimal("1e-9")
    assert abs(risk.convexity - fd_conv) <= Decimal("1e-6")
    assert abs(risk.dv01 - fd_dv01) <= Decimal("1e-4")


def test_public_compute_risk_rounds_to_6dp() -> None:
    sheet = _sheet()
    rounded = compute_risk(sheet, Decimal("0.08"), date(2024, 1, 15))
    assert rounded.dirty_price == Decimal("105.154194")
    assert rounded.macaulay_duration.as_tuple().exponent == -6
    assert rounded.modified_duration.as_tuple().exponent == -6
    assert rounded.convexity.as_tuple().exponent == -6
    assert rounded.dv01.as_tuple().exponent == -6


def test_invalid_risk_inputs_rejected() -> None:
    sheet = _sheet()
    with pytest.raises(TypeError, match="Decimal"):
        compute_risk(sheet, 0.05, date(2024, 1, 15))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1 \\+ y/f"):
        compute_risk(sheet, Decimal("-1.0"), date(2024, 1, 15))
