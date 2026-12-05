"""Reference Decimal bond pricing and accrued interest."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
from decimal import Decimal, localcontext

from bond_engine.daycount import DECIMAL_CONTEXT, DayCountConvention, days, year_fraction
from bond_engine.models import BondTermSheet, PricingResult, validate_settlement_date
from bond_engine.schedule import SchedulePeriod, build_schedule_periods, generate_schedule

_SIX_DP = Decimal("0.000001")
_HUNDRED = Decimal("100")


def round_price_6dp(value: Decimal) -> Decimal:
    """Round a Decimal price at the public output boundary to 6 decimal places."""
    with localcontext(DECIMAL_CONTEXT):
        return value.quantize(_SIX_DP)


def _validate_yield(yield_to_maturity: Decimal, coupon_frequency: int) -> Decimal:
    """Validate finite Decimal yield and positive periodic compounding base (1 + y/f > 0)."""
    if not isinstance(yield_to_maturity, Decimal):
        raise TypeError(
            f"yield_to_maturity must be a Decimal in the reference path, "
            f"got {type(yield_to_maturity)}"
        )
    if not yield_to_maturity.is_finite():
        raise ValueError("yield_to_maturity must be finite")
    with localcontext(DECIMAL_CONTEXT):
        base = Decimal("1") + (yield_to_maturity / Decimal(coupon_frequency))
        if base <= Decimal("0"):
            raise ValueError(
                f"Invalid yield {yield_to_maturity}: compounding factor 1 + y/f must be > 0"
            )
    return yield_to_maturity


def _zero_coupon_notional_ref(maturity_date: date, frequency: int) -> tuple[date, date]:
    """Build a regular notional reference period ending at maturity for ACT/ACT ICMA."""
    step_months = 12 // frequency
    total_months = maturity_date.year * 12 + (maturity_date.month - 1) - step_months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    last_day = std_calendar.monthrange(target_year, target_month)[1]
    ref_start = date(target_year, target_month, min(maturity_date.day, last_day))
    return (ref_start, maturity_date)


def _period_remaining_fraction(
    settlement_date: date,
    period: SchedulePeriod,
    term_sheet: BondTermSheet,
) -> Decimal:
    """Compute remaining period fraction w in periods from settlement to accrual_end."""
    if settlement_date == period.accrual_start and not period.is_stub:
        return Decimal("1")

    if not period.is_stub:
        denom_days = days(period.accrual_start, period.accrual_end, term_sheet.day_count)
        if denom_days > 0:
            num_days = days(settlement_date, period.accrual_end, term_sheet.day_count)
            return Decimal(num_days) / Decimal(denom_days)
        return Decimal((period.accrual_end - settlement_date).days) / Decimal(
            (period.accrual_end - period.accrual_start).days
        )

    yf_rem = year_fraction(
        settlement_date,
        period.accrual_end,
        term_sheet.day_count,
        ref_period=period.notional_ref,
        frequency=term_sheet.coupon_frequency,
    )
    if yf_rem == Decimal("0"):
        ref_days = (period.notional_ref[1] - period.notional_ref[0]).days
        return Decimal((period.accrual_end - settlement_date).days) / Decimal(ref_days)
    return Decimal(term_sheet.coupon_frequency) * yf_rem


def remaining_cash_flows_with_exponents(
    term_sheet: BondTermSheet,
    settlement_date: date,
) -> tuple[Decimal, list[tuple[Decimal, Decimal]]]:
    """Return (accrued_interest, [(exponent_in_periods, cash_flow_total), ...]).

    All values use full 34-digit Decimal precision without intermediate rounding.
    """
    validate_settlement_date(term_sheet, settlement_date)

    with localcontext(DECIMAL_CONTEXT):
        if term_sheet.coupon_rate == Decimal("0") and term_sheet.amortization is None:
            ref_period: tuple[date, date] | None = None
            if term_sheet.day_count is DayCountConvention.ACT_ACT_ICMA:
                ref_period = _zero_coupon_notional_ref(
                    term_sheet.maturity_date,
                    term_sheet.coupon_frequency,
                )
            t_years = year_fraction(
                settlement_date,
                term_sheet.maturity_date,
                term_sheet.day_count,
                ref_period=ref_period,
                frequency=term_sheet.coupon_frequency,
            )
            exponent = Decimal(term_sheet.coupon_frequency) * t_years
            return Decimal("0"), [(exponent, term_sheet.effective_redemption_value)]

        periods = build_schedule_periods(term_sheet)
        schedule = generate_schedule(term_sheet)

        first_idx = next(
            idx
            for idx, row in enumerate(schedule.rows)
            if row.accrual_end > settlement_date
        )

        row0 = schedule.rows[first_idx]
        per0 = periods[first_idx]
        period_principal = (
            term_sheet.face_value
            if first_idx == 0
            else schedule.rows[first_idx - 1].outstanding_principal
        )

        if (
            settlement_date == row0.accrual_start
            or term_sheet.coupon_rate == Decimal("0")
            or period_principal == Decimal("0")
        ):
            accrued = Decimal("0")
        else:
            yf_accrued = year_fraction(
                row0.accrual_start,
                settlement_date,
                term_sheet.day_count,
                ref_period=per0.notional_ref,
                frequency=term_sheet.coupon_frequency,
            )
            accrued = period_principal * term_sheet.coupon_rate * yf_accrued

        cum_exp = _period_remaining_fraction(settlement_date, per0, term_sheet)
        flows: list[tuple[Decimal, Decimal]] = [(cum_exp, row0.total)]

        freq_dec = Decimal(term_sheet.coupon_frequency)
        for idx in range(first_idx + 1, len(periods)):
            per_j = periods[idx]
            if not per_j.is_stub:
                step_exp = Decimal("1")
            else:
                yf_j = year_fraction(
                    per_j.accrual_start,
                    per_j.accrual_end,
                    term_sheet.day_count,
                    ref_period=per_j.notional_ref,
                    frequency=term_sheet.coupon_frequency,
                )
                step_exp = freq_dec * yf_j
            cum_exp += step_exp
            flows.append((cum_exp, schedule.rows[idx].total))

        return accrued, flows


def accrued_interest(term_sheet: BondTermSheet, settlement_date: date) -> Decimal:
    """Compute exact unrounded accrued interest in actual face currency units."""
    accrued, _ = remaining_cash_flows_with_exponents(term_sheet, settlement_date)
    return accrued


def price_bond_exact(
    term_sheet: BondTermSheet,
    yield_to_maturity: Decimal,
    settlement_date: date,
) -> PricingResult:
    """Price a bond using the Decimal(prec=34) reference path with no intermediate rounding."""
    _validate_yield(yield_to_maturity, term_sheet.coupon_frequency)
    accrued, flows = remaining_cash_flows_with_exponents(term_sheet, settlement_date)

    with localcontext(DECIMAL_CONTEXT):
        comp_base = Decimal("1") + (yield_to_maturity / Decimal(term_sheet.coupon_frequency))
        dirty = Decimal("0")
        for exp, cf in flows:
            if cf != Decimal("0"):
                dirty += cf / (comp_base**exp)

        clean = dirty - accrued
        scale = _HUNDRED / term_sheet.face_value
        accrued_100 = accrued * scale
        dirty_100 = dirty * scale
        clean_100 = dirty_100 - accrued_100

    return PricingResult(
        isin=term_sheet.isin,
        settlement_date=settlement_date,
        yield_to_maturity=yield_to_maturity,
        accrued_interest=accrued,
        clean_price=clean,
        dirty_price=dirty,
        accrued_per_100=accrued_100,
        clean_per_100=clean_100,
        dirty_per_100=dirty_100,
    )


def price_bond(
    term_sheet: BondTermSheet,
    yield_to_maturity: Decimal,
    settlement_date: date,
) -> PricingResult:
    """Price a bond and round public price outputs to 6 decimal places (ROUND_HALF_EVEN)."""
    exact = price_bond_exact(term_sheet, yield_to_maturity, settlement_date)
    with localcontext(DECIMAL_CONTEXT):
        dirty = round_price_6dp(exact.dirty_price)
        accrued = round_price_6dp(exact.accrued_interest)
        clean = dirty - accrued

        dirty_100 = round_price_6dp(exact.dirty_per_100)
        accrued_100 = round_price_6dp(exact.accrued_per_100)
        clean_100 = dirty_100 - accrued_100

    return PricingResult(
        isin=exact.isin,
        settlement_date=exact.settlement_date,
        yield_to_maturity=exact.yield_to_maturity,
        accrued_interest=accrued,
        clean_price=clean,
        dirty_price=dirty,
        accrued_per_100=accrued_100,
        clean_per_100=clean_100,
        dirty_per_100=dirty_100,
    )
