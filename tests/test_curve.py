"""Tests for yield curve interpolation, curve pricing, and Z-spread solver (Phase P5)."""

from datetime import date
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from bond_engine.curve import (
    discount_factor,
    interpolate_zero_rate,
    price_bond_curve,
    price_bond_curve_exact,
    solve_z_spread,
)
from bond_engine.daycount import DECIMAL_CONTEXT
from bond_engine.models import BondTermSheet, CurvePoint, ZeroCurve
from bond_engine.pricing import price_bond_exact


def _sheet(**overrides: object) -> BondTermSheet:
    defaults: dict[str, object] = {
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.08"),
        "coupon_frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2027, 1, 15),
        "day_count": "ACT/ACT ICMA",
    }
    defaults.update(overrides)
    return BondTermSheet(**defaults)


class TestCurveInterpolation:
    """Linear zero-rate and log-linear DF interpolation with flat extrapolation."""

    def test_linear_interpolation_and_flat_extrapolation(self) -> None:
        # Unsorted input knots should sort cleanly
        curve = ZeroCurve(
            points=[
                CurvePoint(tenor=Decimal("5"), zero_rate=Decimal("0.06")),
                CurvePoint(tenor=Decimal("1"), zero_rate=Decimal("0.04")),
                CurvePoint(tenor=Decimal("3"), zero_rate=Decimal("0.05")),
            ],
            interpolation="linear",
        )
        assert interpolate_zero_rate(curve, Decimal("0.25")) == Decimal("0.04")
        assert interpolate_zero_rate(curve, Decimal("1")) == Decimal("0.04")
        assert interpolate_zero_rate(curve, Decimal("2")) == Decimal("0.045")
        assert interpolate_zero_rate(curve, Decimal("10")) == Decimal("0.06")

    def test_log_linear_df_interpolation_midpoint_geometric_mean(self) -> None:
        curve = ZeroCurve(
            points=[
                CurvePoint(tenor=Decimal("1"), zero_rate=Decimal("0.04")),
                CurvePoint(tenor=Decimal("3"), zero_rate=Decimal("0.06")),
            ],
            interpolation="log_linear",
            compounding="continuous",
        )
        df1 = discount_factor(curve, Decimal("1"))
        df3 = discount_factor(curve, Decimal("3"))
        df2 = discount_factor(curve, Decimal("2"))
        with localcontext(DECIMAL_CONTEXT):
            # Log-linear DF at midpoint equals geometric mean sqrt(DF(1) * DF(3))
            assert abs(df2 - (df1 * df3).sqrt()) <= Decimal("1e-30")

    def test_zero_tenor_knot_log_linear(self) -> None:
        curve = ZeroCurve(
            points=[
                CurvePoint(tenor=Decimal("0"), zero_rate=Decimal("0.03")),
                CurvePoint(tenor=Decimal("2"), zero_rate=Decimal("0.05")),
            ],
            interpolation="log-linear",
        )
        assert discount_factor(curve, Decimal("0")) == Decimal("1")
        assert interpolate_zero_rate(curve, Decimal("1")) == Decimal("0.05")


class TestCurvePricingAndInvariantI11:
    """Hand-computed curve pricing and Invariant I11 flat-curve equivalence."""

    def test_hand_computed_continuous_curve_pricing_with_z_spread(self) -> None:
        sheet = _sheet(
            coupon_rate=Decimal("0.10"),
            coupon_frequency=1,
            maturity_date=date(2026, 1, 15),
        )
        curve = ZeroCurve(
            points=[
                CurvePoint(tenor=Decimal("1"), zero_rate=Decimal("0.04")),
                CurvePoint(tenor=Decimal("2"), zero_rate=Decimal("0.06")),
            ],
            compounding="continuous",
        )
        res = price_bond_curve_exact(
            sheet,
            curve,
            date(2024, 1, 15),
            z_spread=Decimal("0.01"),
        )
        with localcontext(DECIMAL_CONTEXT):
            expected = Decimal("10") * Decimal("-0.05").exp() + Decimal("110") * (
                Decimal("-0.07") * Decimal("2")
            ).exp()
        assert abs(res.dirty_price - expected) <= Decimal("1e-30")

        rounded = price_bond_curve(sheet, curve, date(2024, 1, 15), z_spread=Decimal("0.01"))
        assert rounded.dirty_price == rounded.clean_price + rounded.accrued_interest

    @pytest.mark.parametrize("interp", ["linear", "log_linear"])
    @pytest.mark.parametrize("y", [Decimal("-0.02"), Decimal("0"), Decimal("0.075")])
    def test_i11_flat_curve_equals_yield_pricing(self, interp: str, y: Decimal) -> None:
        sheet = _sheet(face_value=Decimal("1000"), coupon_frequency=2)
        settle = date(2024, 4, 15)
        yield_priced = price_bond_exact(sheet, y, settle)

        # Direct equivalence under periodic compounding matching bond frequency
        flat_periodic = ZeroCurve(
            points=[
                CurvePoint(tenor=Decimal("0.5"), zero_rate=y),
                CurvePoint(tenor=Decimal("5"), zero_rate=y),
            ],
            interpolation=interp,
            compounding="periodic",
        )
        cp_periodic = price_bond_curve_exact(sheet, flat_periodic, settle)
        assert abs(cp_periodic.dirty_price - yield_priced.dirty_price) <= Decimal("1e-28")
        assert abs(cp_periodic.clean_price - yield_priced.clean_price) <= Decimal("1e-28")

        # Exact equivalence under continuous compounding via z_cont = f * ln(1 + y/f)
        with localcontext(DECIMAL_CONTEXT):
            f_dec = Decimal(sheet.coupon_frequency)
            z_cont = f_dec * (Decimal("1") + y / f_dec).ln()
        flat_cont = ZeroCurve(
            points=[
                CurvePoint(tenor=Decimal("0.5"), zero_rate=z_cont),
                CurvePoint(tenor=Decimal("5"), zero_rate=z_cont),
            ],
            interpolation=interp,
            compounding="continuous",
        )
        cp_cont = price_bond_curve_exact(sheet, flat_cont, settle)
        assert abs(cp_cont.dirty_price - yield_priced.dirty_price) <= Decimal("1e-28")


class TestZSpreadSolver:
    """Z-spread round-trip and validation tests."""

    @pytest.mark.parametrize("compounding", ["continuous", "periodic"])
    @pytest.mark.parametrize(
        "target_spread",
        [Decimal("-0.015"), Decimal("0"), Decimal("0.025")],
    )
    @pytest.mark.parametrize("price_type", ["clean", "dirty"])
    def test_z_spread_round_trip(
        self,
        compounding: str,
        target_spread: Decimal,
        price_type: str,
    ) -> None:
        sheet = _sheet(face_value=Decimal("1000"), coupon_frequency=2)
        settle = date(2024, 4, 15)
        curve = ZeroCurve(
            points=[
                CurvePoint(tenor=Decimal("0.5"), zero_rate=Decimal("0.03")),
                CurvePoint(tenor=Decimal("2"), zero_rate=Decimal("0.045")),
                CurvePoint(tenor=Decimal("5"), zero_rate=Decimal("0.055")),
            ],
            interpolation="linear",
            compounding=compounding,
        )
        priced = price_bond_curve_exact(sheet, curve, settle, z_spread=target_spread)
        obs_price = priced.clean_price if price_type == "clean" else priced.dirty_price

        solved = solve_z_spread(sheet, curve, obs_price, settle, price_type=price_type)  # type: ignore[arg-type]
        assert solved.converged is True
        assert solved.iterations <= 100
        assert abs(solved.z_spread - target_spread) <= Decimal("1e-10")

    def test_z_spread_per_100_scaling(self) -> None:
        sheet = _sheet(face_value=Decimal("1000"))
        settle = date(2024, 1, 15)
        curve = ZeroCurve(
            points=[CurvePoint(tenor=Decimal("1"), zero_rate=Decimal("0.04"))]
        )
        priced = price_bond_curve_exact(sheet, curve, settle, z_spread=Decimal("0.0125"))
        solved = solve_z_spread(
            sheet,
            curve,
            priced.clean_per_100,
            settle,
            price_type="clean",
            is_per_100=True,
        )
        assert solved.converged is True
        assert abs(solved.z_spread - Decimal("0.0125")) <= Decimal("1e-10")


class TestCurveValidation:
    """Reject invalid curves and inputs."""

    def test_rejects_invalid_curves_and_inputs(self) -> None:
        with pytest.raises(ValidationError, match="empty"):
            ZeroCurve(points=[])
        with pytest.raises(ValidationError, match="Duplicate tenor"):
            ZeroCurve(
                points=[
                    CurvePoint(tenor=Decimal("1"), zero_rate=Decimal("0.04")),
                    CurvePoint(tenor=Decimal("1"), zero_rate=Decimal("0.05")),
                ]
            )
        with pytest.raises(ValidationError, match="non-negative"):
            CurvePoint(tenor=Decimal("-0.5"), zero_rate=Decimal("0.04"))

        curve = ZeroCurve(points=[CurvePoint(tenor=Decimal("1"), zero_rate=Decimal("0.04"))])
        sheet = _sheet()
        with pytest.raises(TypeError, match="Decimal"):
            interpolate_zero_rate(curve, 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="strictly positive"):
            solve_z_spread(sheet, curve, Decimal("0"), date(2024, 1, 15), price_type="dirty")
