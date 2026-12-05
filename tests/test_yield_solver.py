"""Tests for yield-to-maturity solver (Phase P4)."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.models import AmortizationEntry, BondTermSheet
from bond_engine.pricing import price_bond_exact
from bond_engine.yield_solver import solve_yield


def _sheet(**overrides: object) -> BondTermSheet:
    defaults: dict[str, object] = {
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.08"),
        "coupon_frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "day_count": "ACT/ACT ICMA",
    }
    defaults.update(overrides)
    return BondTermSheet(**defaults)


class TestYieldRoundTripAndVectors:
    """Invariant I3 round-trips and regime coverage."""

    @pytest.mark.parametrize(
        "target_y",
        [
            Decimal("-0.035"),
            Decimal("0"),
            Decimal("0.08"),
            Decimal("0.15"),
            Decimal("1.25"),
        ],
    )
    @pytest.mark.parametrize("price_type", ["clean", "dirty"])
    def test_i3_round_trip_clean_and_dirty(
        self,
        target_y: Decimal,
        price_type: str,
    ) -> None:
        sheet = _sheet()
        settle = date(2024, 4, 15)  # mid-period with accrued
        priced = price_bond_exact(sheet, target_y, settle)
        input_price = priced.clean_price if price_type == "clean" else priced.dirty_price

        solved = solve_yield(sheet, input_price, settle, price_type=price_type)  # type: ignore[arg-type]
        assert solved.converged is True
        assert solved.iterations <= 100
        assert abs(solved.yield_to_maturity - target_y) <= Decimal("1e-10")

    def test_zero_coupon_round_trip(self) -> None:
        sheet = _sheet(coupon_rate=Decimal("0"), day_count="ACT/365F")
        settle = date(2024, 6, 1)
        for y in (Decimal("-0.02"), Decimal("0"), Decimal("0.07"), Decimal("0.80")):
            priced = price_bond_exact(sheet, y, settle)
            solved = solve_yield(sheet, priced.clean_price, settle, price_type="clean")
            assert solved.converged is True
            assert abs(solved.yield_to_maturity - y) <= Decimal("1e-10")

    def test_prices_far_from_par_and_100y_bond(self) -> None:
        century = _sheet(
            coupon_rate=Decimal("0.05"),
            coupon_frequency=1,
            maturity_date=date(2124, 1, 15),
            day_count="30/360 US",
        )
        # Deep discount (price ~ 10) and high premium (price ~ 250)
        for price in (Decimal("10"), Decimal("250")):
            solved = solve_yield(century, price, date(2024, 1, 15), price_type="clean")
            assert solved.converged is True
            repriced = price_bond_exact(century, solved.yield_to_maturity, date(2024, 1, 15))
            assert abs(repriced.clean_price - price) <= Decimal("1e-12")

    def test_bisection_fallback_from_bad_initial_guess(self) -> None:
        sheet = _sheet(coupon_frequency=2)
        settle = date(2024, 1, 15)
        priced = price_bond_exact(sheet, Decimal("0.05"), settle)
        # Force an extreme initial guess near upper bracket
        solved = solve_yield(
            sheet,
            priced.clean_price,
            settle,
            initial_guess=Decimal("4.99"),
        )
        assert solved.converged is True
        assert abs(solved.yield_to_maturity - Decimal("0.05")) <= Decimal("1e-10")

    def test_per_100_scaling_and_amortizing_bond(self) -> None:
        sheet = _sheet(
            face_value=Decimal("1000"),
            coupon_frequency=1,
            maturity_date=date(2026, 1, 15),
            amortization=[
                AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.5")),
                AmortizationEntry(date=date(2026, 1, 15), principal_fraction=Decimal("0.5")),
            ],
        )
        settle = date(2024, 7, 1)
        y = Decimal("0.065")
        priced = price_bond_exact(sheet, y, settle)
        solved = solve_yield(
            sheet,
            priced.clean_per_100,
            settle,
            price_type="clean",
            is_per_100=True,
        )
        assert solved.converged is True
        assert abs(solved.yield_to_maturity - y) <= Decimal("1e-10")


class TestYieldValidationAndNonConvergence:
    """Reject invalid prices and report non-convergence cleanly."""

    def test_rejects_invalid_inputs(self) -> None:
        sheet = _sheet()
        settle = date(2024, 1, 15)
        with pytest.raises(ValueError, match="strictly positive"):
            solve_yield(sheet, Decimal("0"), settle, price_type="dirty")
        with pytest.raises(ValueError, match="strictly positive"):
            solve_yield(sheet, Decimal("-10"), settle, price_type="clean")
        with pytest.raises(ValueError, match="price_type"):
            solve_yield(sheet, Decimal("100"), settle, price_type="mid")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Decimal"):
            solve_yield(sheet, 100.0, settle)  # type: ignore[arg-type]

    def test_reports_non_converged_when_iterations_insufficient(self) -> None:
        sheet = _sheet()
        settle = date(2024, 1, 15)
        priced = price_bond_exact(sheet, Decimal("0.03"), settle)
        solved = solve_yield(
            sheet,
            priced.clean_price,
            settle,
            max_iterations=1,
            initial_guess=Decimal("3.0"),
        )
        assert solved.converged is False
        assert solved.iterations == 1
