"""Yield curve interpolation, curve-based bond pricing, and Z-spread solver."""

from __future__ import annotations

from bisect import bisect_right
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal

from bond_engine.daycount import DECIMAL_CONTEXT
from bond_engine.models import (
    BondTermSheet,
    CurvePricingResult,
    ZeroCurve,
    ZSpreadResult,
)
from bond_engine.pricing import remaining_cash_flows_with_exponents, round_price_6dp

_HUNDRED = Decimal("100")
_BRACKET_LOW = Decimal("-0.5")
_BRACKET_HIGH = Decimal("5.0")
_DEFAULT_TOLERANCE = Decimal("1e-12")
_HALF = Decimal("0.5")
_TWO = Decimal("2")


def _validate_decimal_input(value: Decimal, label: str) -> Decimal:
    """Validate that value is a finite Decimal."""
    if not isinstance(value, Decimal):
        raise TypeError(f"{label} must be a Decimal in the reference path, got {type(value)}")
    if not value.is_finite():
        raise ValueError(f"{label} must be finite")
    return value


def _log_df_at_knot(rate: Decimal, tenor: Decimal, compounding: str, freq_dec: Decimal) -> Decimal:
    """Compute ln(DF(t)) at a curve knot."""
    if tenor == Decimal("0"):
        return Decimal("0")
    if compounding == "continuous":
        return -rate * tenor
    base = Decimal("1") + rate / freq_dec
    if base <= Decimal("0"):
        raise ValueError(f"Curve zero rate {rate} violates 1 + z/f > 0 for periodic compounding")
    return -freq_dec * tenor * base.ln()


def interpolate_zero_rate(curve: ZeroCurve, tenor: Decimal, frequency: int = 1) -> Decimal:
    """Interpolate zero rate at tenor (years) with flat extrapolation outside knot bounds."""
    _validate_decimal_input(tenor, "tenor")
    if tenor < Decimal("0"):
        raise ValueError(f"tenor must be non-negative, got {tenor}")
    if frequency <= 0:
        raise ValueError(f"frequency must be positive, got {frequency}")

    pts = curve.points
    if tenor <= pts[0].tenor:
        return pts[0].zero_rate
    if tenor >= pts[-1].tenor:
        return pts[-1].zero_rate

    tenors = [p.tenor for p in pts]
    idx = bisect_right(tenors, tenor) - 1
    p0 = pts[idx]
    p1 = pts[idx + 1]
    if tenor == p0.tenor:
        return p0.zero_rate

    with localcontext(DECIMAL_CONTEXT):
        weight = (tenor - p0.tenor) / (p1.tenor - p0.tenor)
        if curve.interpolation == "linear":
            return p0.zero_rate + (p1.zero_rate - p0.zero_rate) * weight

        # Log-linear interpolation on discount factors: linear interpolation of ln(DF(t)).
        freq_dec = Decimal(frequency)
        ln_df0 = _log_df_at_knot(p0.zero_rate, p0.tenor, curve.compounding, freq_dec)
        ln_df1 = _log_df_at_knot(p1.zero_rate, p1.tenor, curve.compounding, freq_dec)
        ln_df = ln_df0 + (ln_df1 - ln_df0) * weight

        if curve.compounding == "continuous":
            return -ln_df / tenor
        return freq_dec * ((-ln_df / (freq_dec * tenor)).exp() - Decimal("1"))


def _df_from_rate(
    rate: Decimal,
    tenor: Decimal,
    compounding: str,
    freq_dec: Decimal,
) -> Decimal:
    """Compute discount factor DF(t) from zero rate (including any spread)."""
    if tenor == Decimal("0"):
        return Decimal("1")
    if compounding == "continuous":
        return (-rate * tenor).exp()
    base = Decimal("1") + rate / freq_dec
    if base <= Decimal("0"):
        raise ValueError(f"Rate {rate} violates 1 + z/f > 0 for periodic compounding")
    return base ** (-freq_dec * tenor)


def discount_factor(
    curve: ZeroCurve,
    tenor: Decimal,
    z_spread: Decimal = Decimal("0"),
    frequency: int = 1,
) -> Decimal:
    """Compute discount factor at tenor (years) under the curve and optional z_spread."""
    _validate_decimal_input(tenor, "tenor")
    _validate_decimal_input(z_spread, "z_spread")
    with localcontext(DECIMAL_CONTEXT):
        base_rate = interpolate_zero_rate(curve, tenor, frequency=frequency)
        return _df_from_rate(base_rate + z_spread, tenor, curve.compounding, Decimal(frequency))


def _curve_price_and_derivative(
    flow_rates: list[tuple[Decimal, Decimal, Decimal]],
    compounding: str,
    freq_dec: Decimal,
    z_spread: Decimal,
) -> tuple[Decimal, Decimal]:
    """Evaluate curve dirty price and dP/d(z_spread) for precomputed (t_years, cf, base_z)."""
    dirty = Decimal("0")
    dp_ds = Decimal("0")
    for t_years, cf, base_z in flow_rates:
        if cf == Decimal("0"):
            continue
        eff_rate = base_z + z_spread
        if compounding == "continuous":
            pv = cf * (-eff_rate * t_years).exp()
            dirty += pv
            dp_ds -= t_years * pv
        else:
            base = Decimal("1") + eff_rate / freq_dec
            if base <= Decimal("0"):
                raise ValueError(f"Spread {z_spread} violates 1 + (z + s)/f > 0")
            pv = cf * (base ** (-freq_dec * t_years))
            dirty += pv
            dp_ds -= (t_years * pv) / base
    return dirty, dp_ds


def price_bond_curve_exact(
    term_sheet: BondTermSheet,
    curve: ZeroCurve,
    settlement_date: date,
    z_spread: Decimal = Decimal("0"),
) -> CurvePricingResult:
    """Price a bond against a zero curve using full 34-digit Decimal precision."""
    _validate_decimal_input(z_spread, "z_spread")
    accrued, flows = remaining_cash_flows_with_exponents(term_sheet, settlement_date)

    with localcontext(DECIMAL_CONTEXT):
        freq_dec = Decimal(term_sheet.coupon_frequency)
        dirty = Decimal("0")
        for exp_periods, cf in flows:
            if cf != Decimal("0"):
                t_years = exp_periods / freq_dec
                df = discount_factor(
                    curve,
                    t_years,
                    z_spread=z_spread,
                    frequency=term_sheet.coupon_frequency,
                )
                dirty += cf * df

        clean = dirty - accrued
        scale = _HUNDRED / term_sheet.face_value
        accrued_100 = accrued * scale
        dirty_100 = dirty * scale
        clean_100 = dirty_100 - accrued_100

    return CurvePricingResult(
        isin=term_sheet.isin,
        settlement_date=settlement_date,
        z_spread=z_spread,
        accrued_interest=accrued,
        clean_price=clean,
        dirty_price=dirty,
        accrued_per_100=accrued_100,
        clean_per_100=clean_100,
        dirty_per_100=dirty_100,
    )


def price_bond_curve(
    term_sheet: BondTermSheet,
    curve: ZeroCurve,
    settlement_date: date,
    z_spread: Decimal = Decimal("0"),
) -> CurvePricingResult:
    """Price a bond against a zero curve and round public prices to 6 decimal places."""
    exact = price_bond_curve_exact(term_sheet, curve, settlement_date, z_spread=z_spread)
    with localcontext(DECIMAL_CONTEXT):
        dirty = round_price_6dp(exact.dirty_price)
        accrued = round_price_6dp(exact.accrued_interest)
        clean = dirty - accrued

        dirty_100 = round_price_6dp(exact.dirty_per_100)
        accrued_100 = round_price_6dp(exact.accrued_per_100)
        clean_100 = dirty_100 - accrued_100

    return CurvePricingResult(
        isin=exact.isin,
        settlement_date=exact.settlement_date,
        z_spread=exact.z_spread,
        accrued_interest=accrued,
        clean_price=clean,
        dirty_price=dirty,
        accrued_per_100=accrued_100,
        clean_per_100=clean_100,
        dirty_per_100=dirty_100,
    )


def solve_z_spread(
    term_sheet: BondTermSheet,
    curve: ZeroCurve,
    price: Decimal,
    settlement_date: date,
    price_type: Literal["clean", "dirty"] = "clean",
    is_per_100: bool = False,
    tolerance: Decimal = _DEFAULT_TOLERANCE,
    max_iterations: int = 100,
) -> ZSpreadResult:
    """Solve constant Z-spread over a zero curve matching a given clean or dirty price."""
    _validate_decimal_input(price, "price")
    _validate_decimal_input(tolerance, "tolerance")
    if tolerance <= Decimal("0"):
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")

    normalized_type = price_type.strip().lower()
    if normalized_type not in {"clean", "dirty"}:
        raise ValueError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")

    accrued, flows = remaining_cash_flows_with_exponents(term_sheet, settlement_date)

    with localcontext(DECIMAL_CONTEXT):
        freq_dec = Decimal(term_sheet.coupon_frequency)
        scaled_price = price * term_sheet.face_value / _HUNDRED if is_per_100 else price
        target_dirty = scaled_price + accrued if normalized_type == "clean" else scaled_price
        target_clean = target_dirty - accrued

        if target_dirty <= Decimal("0"):
            raise ValueError(
                f"Target dirty price must be strictly positive, got {target_dirty}"
            )

        effective_tol = min(tolerance, tolerance * (term_sheet.face_value / _HUNDRED))

        flow_rates: list[tuple[Decimal, Decimal, Decimal]] = []
        for exp_periods, cf in flows:
            t_years = exp_periods / freq_dec
            base_z = interpolate_zero_rate(curve, t_years, frequency=term_sheet.coupon_frequency)
            flow_rates.append((t_years, cf, base_z))

        lo = _BRACKET_LOW
        if curve.compounding == "periodic":
            min_z = min(z for _, _, z in flow_rates)
            domain_lo = -freq_dec - min_z + Decimal("1e-6")
            if lo < domain_lo:
                lo = domain_lo
        hi = _BRACKET_HIGH
        if lo >= hi:
            raise ValueError("Cannot construct valid Z-spread bracket over curve")

        p_lo, _ = _curve_price_and_derivative(flow_rates, curve.compounding, freq_dec, lo)
        err_lo = p_lo - target_dirty
        if abs(err_lo) <= effective_tol:
            return ZSpreadResult(
                isin=term_sheet.isin,
                settlement_date=settlement_date,
                z_spread=lo,
                iterations=0,
                converged=True,
                dirty_price=target_dirty,
                clean_price=target_clean,
            )

        p_hi, _ = _curve_price_and_derivative(flow_rates, curve.compounding, freq_dec, hi)
        err_hi = p_hi - target_dirty
        if abs(err_hi) <= effective_tol:
            return ZSpreadResult(
                isin=term_sheet.isin,
                settlement_date=settlement_date,
                z_spread=hi,
                iterations=0,
                converged=True,
                dirty_price=target_dirty,
                clean_price=target_clean,
            )

        is_bracketed = err_lo > Decimal("0") and err_hi < Decimal("0")
        s = Decimal("0")
        if is_bracketed and not (lo < s < hi):
            s = (lo + hi) * _HALF

        prev_abs_err: Decimal | None = None
        for iteration in range(1, max_iterations + 1):
            p_s, dp_ds = _curve_price_and_derivative(flow_rates, curve.compounding, freq_dec, s)
            err = p_s - target_dirty
            abs_err = abs(err)

            if abs_err <= effective_tol:
                return ZSpreadResult(
                    isin=term_sheet.isin,
                    settlement_date=settlement_date,
                    z_spread=s,
                    iterations=iteration,
                    converged=True,
                    dirty_price=target_dirty,
                    clean_price=target_clean,
                )

            if is_bracketed:
                if err > Decimal("0"):
                    lo = s
                else:
                    hi = s

            newton_ok = False
            s_next = s
            if dp_ds != Decimal("0"):
                candidate = s - err / dp_ds
                if is_bracketed:
                    shrinking = prev_abs_err is None or abs_err <= prev_abs_err * _HALF
                    if lo < candidate < hi and shrinking:
                        s_next = candidate
                        newton_ok = True
                else:
                    min_z = min(z for _, _, z in flow_rates)
                    valid_domain = (
                        curve.compounding == "continuous"
                        or Decimal("1") + (min_z + candidate) / freq_dec > Decimal("1e-12")
                    )
                    if valid_domain:
                        s_next = candidate
                        newton_ok = True

            if not newton_ok:
                if is_bracketed:
                    s_next = (lo + hi) * _HALF
                else:
                    return ZSpreadResult(
                        isin=term_sheet.isin,
                        settlement_date=settlement_date,
                        z_spread=s,
                        iterations=iteration,
                        converged=False,
                        dirty_price=target_dirty,
                        clean_price=target_clean,
                    )

            prev_abs_err = abs_err
            s = s_next

        return ZSpreadResult(
            isin=term_sheet.isin,
            settlement_date=settlement_date,
            z_spread=s,
            iterations=max_iterations,
            converged=False,
            dirty_price=target_dirty,
            clean_price=target_clean,
        )
