"""Yield-to-maturity solver using safeguarded Newton-Raphson and bisection fallback."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Literal

from bond_engine.daycount import DECIMAL_CONTEXT
from bond_engine.models import BondTermSheet, YieldResult
from bond_engine.pricing import remaining_cash_flows_with_exponents
from bond_engine.risk import price_and_derivative_from_flows

_BRACKET_LOW = Decimal("-0.5")
_BRACKET_HIGH = Decimal("5.0")
_DEFAULT_TOLERANCE = Decimal("1e-12")
_HALF = Decimal("0.5")
_TWO = Decimal("2")
_HUNDRED = Decimal("100")


def _default_initial_guess(
    term_sheet: BondTermSheet,
    target_dirty: Decimal,
    flows: list[tuple[Decimal, Decimal]],
) -> Decimal:
    """Compute a clean, clamped initial yield guess within (-0.5, 5.0)."""
    if term_sheet.coupon_rate > Decimal("0"):
        guess = term_sheet.coupon_rate * (term_sheet.face_value / target_dirty)
    else:
        total_exp, total_cf = flows[-1]
        years = total_exp / Decimal(term_sheet.coupon_frequency)
        if years > Decimal("0") and total_cf > Decimal("0"):
            # Simple linear approximation avoids fragile fractional power edge cases
            guess = (total_cf / target_dirty - Decimal("1")) / years
        else:
            guess = Decimal("0.05")

    if guess <= Decimal("-0.45"):
        return Decimal("-0.2")
    if guess >= Decimal("4.95"):
        return Decimal("2.0")
    return guess


def solve_yield(
    term_sheet: BondTermSheet,
    price: Decimal,
    settlement_date: date,
    price_type: Literal["clean", "dirty"] = "clean",
    is_per_100: bool = False,
    tolerance: Decimal = _DEFAULT_TOLERANCE,
    max_iterations: int = 100,
    initial_guess: Decimal | None = None,
) -> YieldResult:
    """Solve annualized yield-to-maturity from clean or dirty price.

    Uses Newton-Raphson with analytic derivative and bisection fallback bracketed on [-0.5, 5.0].
    """
    if not isinstance(price, Decimal):
        raise TypeError(f"price must be a Decimal in the reference path, got {type(price)}")
    if not price.is_finite():
        raise ValueError("price must be finite")
    if not isinstance(tolerance, Decimal) or not tolerance.is_finite() or tolerance <= Decimal("0"):
        raise ValueError("tolerance must be a positive finite Decimal")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")

    normalized_type = price_type.strip().lower()
    if normalized_type not in {"clean", "dirty"}:
        raise ValueError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")

    accrued, flows = remaining_cash_flows_with_exponents(term_sheet, settlement_date)

    with localcontext(DECIMAL_CONTEXT):
        scaled_price = (
            price * term_sheet.face_value / _HUNDRED if is_per_100 else price
        )
        target_dirty = scaled_price + accrued if normalized_type == "clean" else scaled_price
        target_clean = target_dirty - accrued

        if target_dirty <= Decimal("0"):
            raise ValueError(
                f"Target dirty price must be strictly positive, got {target_dirty}"
            )

        effective_tol = min(tolerance, tolerance * (term_sheet.face_value / _HUNDRED))

        lo = _BRACKET_LOW
        hi = _BRACKET_HIGH
        p_lo, _ = price_and_derivative_from_flows(flows, term_sheet.coupon_frequency, lo)
        err_lo = p_lo - target_dirty
        if abs(err_lo) <= effective_tol:
            return YieldResult(
                isin=term_sheet.isin,
                settlement_date=settlement_date,
                yield_to_maturity=lo,
                iterations=0,
                converged=True,
                dirty_price=target_dirty,
                clean_price=target_clean,
            )

        p_hi, _ = price_and_derivative_from_flows(flows, term_sheet.coupon_frequency, hi)
        err_hi = p_hi - target_dirty
        if abs(err_hi) <= effective_tol:
            return YieldResult(
                isin=term_sheet.isin,
                settlement_date=settlement_date,
                yield_to_maturity=hi,
                iterations=0,
                converged=True,
                dirty_price=target_dirty,
                clean_price=target_clean,
            )

        is_bracketed = err_lo > Decimal("0") and err_hi < Decimal("0")

        if initial_guess is not None:
            if not isinstance(initial_guess, Decimal) or not initial_guess.is_finite():
                raise ValueError("initial_guess must be a finite Decimal")
            if Decimal("1") + initial_guess / Decimal(term_sheet.coupon_frequency) <= Decimal("0"):
                raise ValueError("initial_guess violates 1 + y/f > 0")
            y = initial_guess
            if is_bracketed and not (lo < y < hi):
                y = (lo + hi) * _HALF
        else:
            y = _default_initial_guess(term_sheet, target_dirty, flows)

        prev_abs_err: Decimal | None = None
        freq_dec = Decimal(term_sheet.coupon_frequency)

        for iteration in range(1, max_iterations + 1):
            p_y, dp_dy = price_and_derivative_from_flows(flows, term_sheet.coupon_frequency, y)
            err = p_y - target_dirty
            abs_err = abs(err)

            if abs_err <= effective_tol:
                return YieldResult(
                    isin=term_sheet.isin,
                    settlement_date=settlement_date,
                    yield_to_maturity=y,
                    iterations=iteration,
                    converged=True,
                    dirty_price=target_dirty,
                    clean_price=target_clean,
                )

            if is_bracketed:
                if err > Decimal("0"):
                    lo = y
                else:
                    hi = y

            newton_ok = False
            y_next = y
            if dp_dy != Decimal("0"):
                candidate = y - err / dp_dy
                if is_bracketed:
                    # Safeguarded Newton: stay strictly inside bracket and require descent.
                    shrinking = prev_abs_err is None or abs_err <= prev_abs_err * _HALF
                    if lo < candidate < hi and shrinking:
                        y_next = candidate
                        newton_ok = True
                else:
                    if Decimal("1") + candidate / freq_dec > Decimal("1e-12"):
                        y_next = candidate
                        newton_ok = True

            if not newton_ok:
                if is_bracketed:
                    y_next = (lo + hi) / _TWO
                else:
                    return YieldResult(
                        isin=term_sheet.isin,
                        settlement_date=settlement_date,
                        yield_to_maturity=y,
                        iterations=iteration,
                        converged=False,
                        dirty_price=target_dirty,
                        clean_price=target_clean,
                    )

            prev_abs_err = abs_err
            y = y_next

        return YieldResult(
            isin=term_sheet.isin,
            settlement_date=settlement_date,
            yield_to_maturity=y,
            iterations=max_iterations,
            converged=False,
            dirty_price=target_dirty,
            clean_price=target_clean,
        )
