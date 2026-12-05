"""Deterministic cash-flow schedule generation for fixed-rate and amortizing bonds."""

from __future__ import annotations

import calendar as std_calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bond_engine.calendar import adjust_date, normalize_holidays
from bond_engine.daycount import DECIMAL_CONTEXT, year_fraction
from bond_engine.models import BondTermSheet, CashFlowRow, CashFlowSchedule


@dataclass(frozen=True, slots=True)
class SchedulePeriod:
    """Internal unadjusted accrual period with stub flag and ICMA reference period."""

    accrual_start: date
    accrual_end: date
    is_stub: bool
    notional_ref: tuple[date, date]


def _is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == std_calendar.monthrange(d.year, d.month)[1]


def _step_months_backward(
    anchor: date,
    step_index: int,
    step_months: int,
    apply_eom: bool,
) -> date:
    """Step backward from anchor by step_index * step_months, honoring EOM if active."""
    total_months = anchor.year * 12 + (anchor.month - 1) - step_index * step_months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    last_day = std_calendar.monthrange(target_year, target_month)[1]
    target_day = last_day if apply_eom else min(anchor.day, last_day)
    return date(target_year, target_month, target_day)


def _build_unadjusted_coupon_periods(term_sheet: BondTermSheet) -> list[SchedulePeriod]:
    """Build unadjusted accrual periods backward from maturity_date."""
    if term_sheet.coupon_rate == Decimal("0"):
        return [
            SchedulePeriod(
                accrual_start=term_sheet.issue_date,
                accrual_end=term_sheet.maturity_date,
                is_stub=False,
                notional_ref=(term_sheet.issue_date, term_sheet.maturity_date),
            )
        ]

    step_months = 12 // term_sheet.coupon_frequency
    apply_eom = term_sheet.end_of_month and _is_end_of_month(term_sheet.maturity_date)
    stop_date = term_sheet.first_coupon_date or term_sheet.issue_date

    future_dates = [term_sheet.maturity_date]
    step_idx = 1
    while True:
        candidate = _step_months_backward(
            term_sheet.maturity_date, step_idx, step_months, apply_eom
        )
        if candidate <= stop_date:
            break
        future_dates.append(candidate)
        step_idx += 1
    future_dates.reverse()

    periods: list[SchedulePeriod] = []

    if term_sheet.first_coupon_date is None:
        first_end = future_dates[0]
        periods.append(
            SchedulePeriod(
                accrual_start=term_sheet.issue_date,
                accrual_end=first_end,
                is_stub=(candidate != term_sheet.issue_date),
                notional_ref=(candidate, first_end),
            )
        )
        for idx in range(len(future_dates) - 1):
            p_start, p_end = future_dates[idx], future_dates[idx + 1]
            periods.append(
                SchedulePeriod(
                    accrual_start=p_start,
                    accrual_end=p_end,
                    is_stub=False,
                    notional_ref=(p_start, p_end),
                )
            )
        return periods

    fc = term_sheet.first_coupon_date
    if fc == term_sheet.maturity_date:
        return [
            SchedulePeriod(
                accrual_start=term_sheet.issue_date,
                accrual_end=term_sheet.maturity_date,
                is_stub=(term_sheet.issue_date != candidate),
                notional_ref=(candidate, term_sheet.maturity_date),
            )
        ]

    if candidate == fc:
        prev_regular = _step_months_backward(
            term_sheet.maturity_date, step_idx + 1, step_months, apply_eom
        )
        periods.append(
            SchedulePeriod(
                accrual_start=term_sheet.issue_date,
                accrual_end=fc,
                is_stub=(term_sheet.issue_date != prev_regular),
                notional_ref=(prev_regular, fc),
            )
        )
        boundaries = [fc, *future_dates]
        for idx in range(len(boundaries) - 1):
            p_start, p_end = boundaries[idx], boundaries[idx + 1]
            periods.append(
                SchedulePeriod(
                    accrual_start=p_start,
                    accrual_end=p_end,
                    is_stub=False,
                    notional_ref=(p_start, p_end),
                )
            )
        return periods

    # Misaligned first_coupon_date: front period -> short stub to backward grid -> regular grid.
    fc_eom = term_sheet.end_of_month and _is_end_of_month(fc)
    prev_fc = _step_months_backward(fc, 1, step_months, fc_eom)
    periods.append(
        SchedulePeriod(
            accrual_start=term_sheet.issue_date,
            accrual_end=fc,
            is_stub=(term_sheet.issue_date != prev_fc),
            notional_ref=(prev_fc, fc),
        )
    )
    periods.append(
        SchedulePeriod(
            accrual_start=fc,
            accrual_end=future_dates[0],
            is_stub=True,
            notional_ref=(candidate, future_dates[0]),
        )
    )
    for idx in range(len(future_dates) - 1):
        p_start, p_end = future_dates[idx], future_dates[idx + 1]
        periods.append(
            SchedulePeriod(
                accrual_start=p_start,
                accrual_end=p_end,
                is_stub=False,
                notional_ref=(p_start, p_end),
            )
        )
    return periods


def _split_periods_for_amortization(
    periods: list[SchedulePeriod],
    amort_dates: list[date],
) -> list[SchedulePeriod]:
    """Split any accrual period containing an off-cycle amortization date."""
    if not amort_dates:
        return periods

    result: list[SchedulePeriod] = []
    for period in periods:
        inner = [d for d in amort_dates if period.accrual_start < d < period.accrual_end]
        if not inner:
            result.append(period)
            continue
        cuts = [period.accrual_start, *inner, period.accrual_end]
        for idx in range(len(cuts) - 1):
            result.append(
                SchedulePeriod(
                    accrual_start=cuts[idx],
                    accrual_end=cuts[idx + 1],
                    is_stub=True,
                    notional_ref=period.notional_ref,
                )
            )
    return result


def build_schedule_periods(term_sheet: BondTermSheet) -> list[SchedulePeriod]:
    """Return unadjusted schedule periods including any amortization splits."""
    base_periods = _build_unadjusted_coupon_periods(term_sheet)
    if term_sheet.amortization is None:
        return base_periods
    amort_dates = [entry.date for entry in term_sheet.amortization]
    return _split_periods_for_amortization(base_periods, amort_dates)


def generate_schedule(term_sheet: BondTermSheet) -> CashFlowSchedule:
    """Generate the full deterministic cash-flow schedule for a BondTermSheet.

    Coupon accruals use unadjusted dates; payment dates apply business-day adjustments.
    """
    periods = build_schedule_periods(term_sheet)
    holiday_set = normalize_holidays(term_sheet.holidays)
    redemption = term_sheet.effective_redemption_value

    amort_map: dict[date, Decimal] = {}
    if term_sheet.amortization is not None:
        amort_map = {entry.date: entry.principal_fraction for entry in term_sheet.amortization}

    rows: list[CashFlowRow] = []
    with localcontext(DECIMAL_CONTEXT):
        remaining_principal = term_sheet.face_value
        total_coupons = Decimal("0")
        total_principal = Decimal("0")
        freq_dec = Decimal(term_sheet.coupon_frequency)

        for idx, period in enumerate(periods):
            period_principal = remaining_principal
            if term_sheet.coupon_rate == Decimal("0") or period_principal == Decimal("0"):
                coupon_amount = Decimal("0")
            elif not period.is_stub:
                coupon_amount = period_principal * term_sheet.coupon_rate / freq_dec
            else:
                yf = year_fraction(
                    period.accrual_start,
                    period.accrual_end,
                    term_sheet.day_count,
                    ref_period=period.notional_ref,
                    frequency=term_sheet.coupon_frequency,
                )
                coupon_amount = period_principal * term_sheet.coupon_rate * yf

            if term_sheet.amortization is not None:
                frac = amort_map.get(period.accrual_end, Decimal("0"))
                principal_amount = redemption * frac
                remaining_principal = remaining_principal - (term_sheet.face_value * frac)
                if abs(remaining_principal) <= Decimal("1e-9"):
                    remaining_principal = Decimal("0")
            elif idx == len(periods) - 1:
                principal_amount = redemption
                remaining_principal = Decimal("0")
            else:
                principal_amount = Decimal("0")

            total_row = coupon_amount + principal_amount
            payment_date = adjust_date(
                period.accrual_end,
                term_sheet.business_day_convention,
                holiday_set,
            )

            rows.append(
                CashFlowRow(
                    accrual_start=period.accrual_start,
                    accrual_end=period.accrual_end,
                    payment_date=payment_date,
                    coupon_amount=coupon_amount,
                    principal_amount=principal_amount,
                    total=total_row,
                    outstanding_principal=remaining_principal,
                )
            )
            total_coupons += coupon_amount
            total_principal += principal_amount

        total_cash_flow = total_coupons + total_principal

    return CashFlowSchedule(
        isin=term_sheet.isin,
        rows=rows,
        total_coupons=total_coupons,
        total_principal=total_principal,
        total_cash_flow=total_cash_flow,
    )
