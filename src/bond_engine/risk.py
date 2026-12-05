"""Analytic bond risk metrics: Macaulay duration, modified duration, convexity, and DV01."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bond_engine.daycount import DECIMAL_CONTEXT
from bond_engine.models import BondTermSheet, RiskMetrics
from bond_engine.pricing import remaining_cash_flows_with_exponents, round_price_6dp

_BP = Decimal("0.0001")
_HUNDRED = Decimal("100")


def price_and_derivative_from_flows(
    flows: list[tuple[Decimal, Decimal]],
    coupon_frequency: int,
    yield_to_maturity: Decimal,
) -> tuple[Decimal, Decimal]:
    """Evaluate exact dirty price P(y) and analytic derivative dP/dy from cash-flow exponents."""
    with localcontext(DECIMAL_CONTEXT):
        freq_dec = Decimal(coupon_frequency)
        comp_base = Decimal("1") + (yield_to_maturity / freq_dec)
        if comp_base <= Decimal("0"):
            raise ValueError(
                f"Invalid yield {yield_to_maturity}: compounding factor 1 + y/f must be > 0"
            )

        dirty = Decimal("0")
        weighted_time = Decimal("0")
        for exp, cf in flows:
            if cf != Decimal("0"):
                pv = cf / (comp_base**exp)
                t_k = exp / freq_dec
                dirty += pv
                weighted_time += t_k * pv

        dp_dy = -weighted_time / comp_base
        return dirty, dp_dy


def compute_risk_exact(
    term_sheet: BondTermSheet,
    yield_to_maturity: Decimal,
    settlement_date: date,
) -> RiskMetrics:
    """Compute exact unrounded analytic risk metrics using Decimal(prec=34)."""
    if not isinstance(yield_to_maturity, Decimal):
        raise TypeError(
            f"yield_to_maturity must be a Decimal in the reference path, "
            f"got {type(yield_to_maturity)}"
        )
    if not yield_to_maturity.is_finite():
        raise ValueError("yield_to_maturity must be finite")

    accrued, flows = remaining_cash_flows_with_exponents(term_sheet, settlement_date)

    with localcontext(DECIMAL_CONTEXT):
        freq_dec = Decimal(term_sheet.coupon_frequency)
        comp_base = Decimal("1") + (yield_to_maturity / freq_dec)
        if comp_base <= Decimal("0"):
            raise ValueError(
                f"Invalid yield {yield_to_maturity}: compounding factor 1 + y/f must be > 0"
            )

        comp_base_sq = comp_base * comp_base
        inv_f = Decimal("1") / freq_dec

        dirty = Decimal("0")
        weighted_time = Decimal("0")
        conv_sum = Decimal("0")

        for exp, cf in flows:
            if cf != Decimal("0"):
                pv = cf / (comp_base**exp)
                t_k = exp / freq_dec
                dirty += pv
                weighted_time += t_k * pv
                conv_sum += pv * t_k * (t_k + inv_f)

        clean = dirty - accrued
        macaulay = weighted_time / dirty
        modified = macaulay / comp_base
        convexity = conv_sum / (dirty * comp_base_sq)
        dv01 = modified * dirty * _BP
        dv01_per_100 = dv01 * (_HUNDRED / term_sheet.face_value)

    return RiskMetrics(
        isin=term_sheet.isin,
        settlement_date=settlement_date,
        yield_to_maturity=yield_to_maturity,
        dirty_price=dirty,
        clean_price=clean,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        dv01_per_100=dv01_per_100,
    )


def compute_risk(
    term_sheet: BondTermSheet,
    yield_to_maturity: Decimal,
    settlement_date: date,
) -> RiskMetrics:
    """Compute risk metrics rounded to 6 decimal places at the public output boundary."""
    exact = compute_risk_exact(term_sheet, yield_to_maturity, settlement_date)
    accrued_exact, _ = remaining_cash_flows_with_exponents(term_sheet, settlement_date)

    with localcontext(DECIMAL_CONTEXT):
        dirty = round_price_6dp(exact.dirty_price)
        accrued = round_price_6dp(accrued_exact)
        clean = dirty - accrued

    return RiskMetrics(
        isin=exact.isin,
        settlement_date=exact.settlement_date,
        yield_to_maturity=exact.yield_to_maturity,
        dirty_price=dirty,
        clean_price=clean,
        macaulay_duration=round_price_6dp(exact.macaulay_duration),
        modified_duration=round_price_6dp(exact.modified_duration),
        convexity=round_price_6dp(exact.convexity),
        dv01=round_price_6dp(exact.dv01),
        dv01_per_100=round_price_6dp(exact.dv01_per_100),
    )
