"""Hypothesis property-based tests for invariants across phases."""

from datetime import date, timedelta
from decimal import Decimal, localcontext

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bond_engine.batch import decimal_relative_error, price_batch
from bond_engine.calendar import BusinessDayConvention, adjust_date, is_business_day
from bond_engine.curve import price_bond_curve_exact, solve_z_spread
from bond_engine.daycount import DECIMAL_CONTEXT, DayCountConvention, days, year_fraction
from bond_engine.elasticity import estimate_elasticity
from bond_engine.models import (
    BatchBondInput,
    BondTermSheet,
    CurvePoint,
    ElasticityObservation,
    ZeroCurve,
)
from bond_engine.pricing import accrued_interest, price_bond, price_bond_exact
from bond_engine.risk import compute_risk_exact
from bond_engine.schedule import generate_schedule
from bond_engine.yield_solver import solve_yield

_DATES = st.dates(min_value=date(1970, 1, 1), max_value=date(2100, 12, 31))
_ADDITIVE_CONVENTIONS = [
    DayCountConvention.ACT_360,
    DayCountConvention.ACT_365F,
    DayCountConvention.ACT_ACT_ISDA,
]
_ALL_NON_ICMA_CONVENTIONS = [
    DayCountConvention.THIRTY_360_US,
    DayCountConvention.THIRTY_E_360,
    *_ADDITIVE_CONVENTIONS,
]
_BD_CONVENTIONS = [
    BusinessDayConvention.FOLLOWING,
    BusinessDayConvention.MODIFIED_FOLLOWING,
    BusinessDayConvention.PRECEDING,
]


@given(d=_DATES, conv=st.sampled_from(_ALL_NON_ICMA_CONVENTIONS))
def test_daycount_zero_on_same_date(d: date, conv: DayCountConvention) -> None:
    """Zero day count and zero year fraction when start == end."""
    assert days(d, d, conv) == 0
    assert year_fraction(d, d, conv) == Decimal("0")


@given(
    d1=_DATES,
    gap1=st.integers(min_value=0, max_value=3650),
    gap2=st.integers(min_value=0, max_value=3650),
    conv=st.sampled_from(_ADDITIVE_CONVENTIONS),
)
def test_actual_daycounts_additive_and_monotone(
    d1: date,
    gap1: int,
    gap2: int,
    conv: DayCountConvention,
) -> None:
    """Actual conventions are monotone and additive across intermediate dates."""
    d2 = d1 + timedelta(days=gap1)
    d3 = d2 + timedelta(days=gap2)
    if d3 > date(2100, 12, 31):
        return

    yf12 = year_fraction(d1, d2, conv)
    yf23 = year_fraction(d2, d3, conv)
    yf13 = year_fraction(d1, d3, conv)

    assert yf12 >= Decimal("0")
    assert yf13 >= yf12
    with localcontext(DECIMAL_CONTEXT):
        assert abs((yf12 + yf23) - yf13) <= Decimal("1e-30")


@given(
    d1=_DATES,
    gap=st.integers(min_value=1, max_value=3650),
    conv=st.sampled_from(_ALL_NON_ICMA_CONVENTIONS),
)
def test_daycount_deterministic_and_invalid_reverse_rejected(
    d1: date,
    gap: int,
    conv: DayCountConvention,
) -> None:
    """Invariant I5 (determinism) & I12 (reject start > end) for day-counts."""
    d2 = d1 + timedelta(days=gap)
    if d2 > date(2100, 12, 31):
        return

    assert year_fraction(d1, d2, conv) == year_fraction(d1, d2, conv)
    assert days(d1, d2, conv) == days(d1, d2, conv)
    with pytest.raises(ValueError, match="on or before"):
        year_fraction(d2, d1, conv)


@given(
    d=_DATES,
    conv=st.sampled_from(_BD_CONVENTIONS),
    hols=st.lists(_DATES, max_size=10),
)
def test_calendar_adjustment_lands_on_business_day_and_is_idempotent(
    d: date,
    conv: BusinessDayConvention,
    hols: list[date],
) -> None:
    """Adjusted date is a valid business day and adjustment is idempotent & deterministic."""
    adjusted = adjust_date(d, conv, hols)
    assert is_business_day(adjusted, hols)
    assert adjust_date(adjusted, conv, hols) == adjusted
    assert adjust_date(d, conv, hols) == adjusted


@given(
    offset1=st.integers(min_value=-365, max_value=365),
    gap1=st.integers(min_value=0, max_value=365),
    gap2=st.integers(min_value=0, max_value=365),
    freq=st.sampled_from([1, 2, 4, 12]),
)
def test_icma_additive_and_monotone(
    offset1: int,
    gap1: int,
    gap2: int,
    freq: int,
) -> None:
    """ACT/ACT ICMA is additive and monotone across notional coupon periods."""
    ref_end_by_freq = {
        1: (date(2023, 1, 15), date(2024, 1, 15)),
        2: (date(2024, 1, 15), date(2024, 7, 15)),
        4: (date(2024, 1, 15), date(2024, 4, 15)),
        12: (date(2024, 1, 15), date(2024, 2, 15)),
    }
    ref = ref_end_by_freq[freq]
    d1 = ref[0] + timedelta(days=offset1)
    d2 = d1 + timedelta(days=gap1)
    d3 = d2 + timedelta(days=gap2)

    yf12 = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ICMA, ref_period=ref, frequency=freq)
    yf23 = year_fraction(d2, d3, DayCountConvention.ACT_ACT_ICMA, ref_period=ref, frequency=freq)
    yf13 = year_fraction(d1, d3, DayCountConvention.ACT_ACT_ICMA, ref_period=ref, frequency=freq)

    assert yf12 >= Decimal("0")
    assert yf13 >= yf12
    with localcontext(DECIMAL_CONTEXT):
        assert abs((yf12 + yf23) - yf13) <= Decimal("1e-30")


@given(
    issue_date=st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)),
    years=st.integers(min_value=1, max_value=20),
    freq=st.sampled_from([1, 2, 4, 12]),
    coupon_bp=st.integers(min_value=0, max_value=1500),
    face_int=st.integers(min_value=10, max_value=10000),
    dc=st.sampled_from(list(DayCountConvention)),
    bdc=st.sampled_from(list(BusinessDayConvention)),
    eom=st.booleans(),
)
def test_schedule_invariants_i5_and_i6(
    issue_date: date,
    years: int,
    freq: int,
    coupon_bp: int,
    face_int: int,
    dc: DayCountConvention,
    bdc: BusinessDayConvention,
    eom: bool,
) -> None:
    """Invariants I5 (determinism) & I6 (cash-flow totals match term sheet)."""
    try:
        maturity_date = date(issue_date.year + years, issue_date.month, issue_date.day)
    except ValueError:
        # Handle Feb 29 issue date landing on non-leap maturity year
        maturity_date = date(issue_date.year + years, issue_date.month, 28)

    sheet = BondTermSheet(
        face_value=Decimal(face_int),
        coupon_rate=Decimal(coupon_bp) / Decimal(10000),
        coupon_frequency=freq,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=dc,
        business_day_convention=bdc,
        end_of_month=eom,
    )
    sched1 = generate_schedule(sheet)
    sched2 = generate_schedule(sheet)

    assert sched1 == sched2
    assert len(sched1.rows) >= 1
    assert sched1.total_principal == sheet.effective_redemption_value
    assert sched1.rows[-1].outstanding_principal == Decimal("0")
    with localcontext(DECIMAL_CONTEXT):
        assert sched1.total_cash_flow == sched1.total_coupons + sched1.total_principal
    for prev_row, cur_row in zip(sched1.rows, sched1.rows[1:], strict=False):
        assert prev_row.accrual_end == cur_row.accrual_start
        assert cur_row.accrual_start < cur_row.accrual_end
        assert cur_row.coupon_amount >= Decimal("0")


@given(
    issue_date=st.dates(min_value=date(2015, 1, 1), max_value=date(2028, 12, 31)),
    years=st.integers(min_value=1, max_value=15),
    freq=st.sampled_from([1, 2, 4, 12]),
    coupon_bp=st.integers(min_value=0, max_value=1200),
    yield_bp=st.integers(min_value=-400, max_value=2000),
    face_int=st.integers(min_value=50, max_value=5000),
    dc=st.sampled_from(list(DayCountConvention)),
    day_offset=st.integers(min_value=0, max_value=5000),
)
def test_pricing_invariants_i5_i7_i8(
    issue_date: date,
    years: int,
    freq: int,
    coupon_bp: int,
    yield_bp: int,
    face_int: int,
    dc: DayCountConvention,
    day_offset: int,
) -> None:
    """Invariants I5 (determinism), I7 (dirty=clean+accrued), I8 (accrued bounds)."""
    try:
        maturity_date = date(issue_date.year + years, issue_date.month, issue_date.day)
    except ValueError:
        maturity_date = date(issue_date.year + years, issue_date.month, 28)

    y = Decimal(yield_bp) / Decimal(10000)
    if Decimal("1") + y / Decimal(freq) <= Decimal("0"):
        return

    sheet = BondTermSheet(
        face_value=Decimal(face_int),
        coupon_rate=Decimal(coupon_bp) / Decimal(10000),
        coupon_frequency=freq,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=dc,
    )
    total_days = (maturity_date - issue_date).days
    settle = issue_date + timedelta(days=day_offset % total_days)

    p1 = price_bond(sheet, y, settle)
    p2 = price_bond(sheet, y, settle)
    assert p1 == p2
    assert p1.dirty_price == p1.clean_price + p1.accrued_interest
    assert p1.dirty_per_100 == p1.clean_per_100 + p1.accrued_per_100
    assert p1.accrued_interest >= Decimal("0")

    exact = price_bond_exact(sheet, y, settle)
    with localcontext(DECIMAL_CONTEXT):
        assert exact.clean_price == exact.dirty_price - exact.accrued_interest
        assert abs(exact.dirty_price - (exact.clean_price + exact.accrued_interest)) <= Decimal(
            "1e-28"
        )

    # I8: check accrued monotonicity within current coupon period
    sched = generate_schedule(sheet)
    cur_row = next(r for r in sched.rows if r.accrual_end > settle)
    assert accrued_interest(sheet, cur_row.accrual_start) == Decimal("0")
    half_days = (cur_row.accrual_end - cur_row.accrual_start).days // 2
    mid = cur_row.accrual_start + timedelta(days=half_days)
    assert accrued_interest(sheet, cur_row.accrual_start) <= accrued_interest(sheet, mid)


@given(
    issue_date=st.dates(min_value=date(2015, 1, 1), max_value=date(2028, 12, 31)),
    years=st.integers(min_value=1, max_value=15),
    freq=st.sampled_from([1, 2, 4, 12]),
    coupon_bp=st.integers(min_value=100, max_value=1200),
    dc=st.sampled_from(list(DayCountConvention)),
)
def test_par_bond_invariant_i1(
    issue_date: date,
    years: int,
    freq: int,
    coupon_bp: int,
    dc: DayCountConvention,
) -> None:
    """Invariant I1: par bond clean price equals face value on coupon dates."""
    try:
        maturity_date = date(issue_date.year + years, issue_date.month, issue_date.day)
    except ValueError:
        maturity_date = date(issue_date.year + years, issue_date.month, 28)

    rate = Decimal(coupon_bp) / Decimal(10000)
    is_leap_feb_issue = issue_date.month == 2 and issue_date.day == 29
    sheet = BondTermSheet(
        face_value=Decimal("100"),
        coupon_rate=rate,
        coupon_frequency=freq,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=dc,
        end_of_month=is_leap_feb_issue,
    )
    res = price_bond(sheet, rate, issue_date)
    assert res.accrued_interest == Decimal("0.000000")
    assert res.clean_price == Decimal("100.000000")


@given(
    issue_date=st.dates(min_value=date(2018, 1, 1), max_value=date(2026, 12, 31)),
    years=st.integers(min_value=1, max_value=15),
    freq=st.sampled_from([1, 2, 4, 12]),
    coupon_bp=st.integers(min_value=0, max_value=1000),
    y1_bp=st.integers(min_value=-300, max_value=1500),
    dy_bp=st.integers(min_value=1, max_value=500),
    dc=st.sampled_from(list(DayCountConvention)),
    day_offset=st.integers(min_value=0, max_value=5000),
)
def test_yield_and_risk_invariants_i2_i3_i9(
    issue_date: date,
    years: int,
    freq: int,
    coupon_bp: int,
    y1_bp: int,
    dy_bp: int,
    dc: DayCountConvention,
    day_offset: int,
) -> None:
    """Invariants I2 (monotonicity), I3 (yield round-trip), and I9 (convexity & DV01)."""
    try:
        maturity_date = date(issue_date.year + years, issue_date.month, issue_date.day)
    except ValueError:
        maturity_date = date(issue_date.year + years, issue_date.month, 28)

    y1 = Decimal(y1_bp) / Decimal(10000)
    y2 = Decimal(y1_bp + dy_bp) / Decimal(10000)
    if Decimal("1") + y1 / Decimal(freq) <= Decimal("0"):
        return

    sheet = BondTermSheet(
        face_value=Decimal("100"),
        coupon_rate=Decimal(coupon_bp) / Decimal(10000),
        coupon_frequency=freq,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=dc,
    )
    total_days = (maturity_date - issue_date).days
    settle = issue_date + timedelta(days=day_offset % total_days)

    p1 = price_bond_exact(sheet, y1, settle)
    p2 = price_bond_exact(sheet, y2, settle)
    # I2: strictly decreasing price with higher yield
    assert p1.dirty_price > p2.dirty_price

    # I3: round trip yield(price(y)) == y within 1e-10
    solved = solve_yield(sheet, p1.clean_price, settle, price_type="clean")
    assert solved.converged is True
    assert abs(solved.yield_to_maturity - y1) <= Decimal("1e-10")

    # I9: positive convexity & DV01 matches bump-and-reprice
    risk = compute_risk_exact(sheet, y1, settle)
    assert risk.convexity > Decimal("0")
    bump = Decimal("1e-6")
    if Decimal("1") + (y1 - bump) / Decimal(freq) > Decimal("0"):
        with localcontext(DECIMAL_CONTEXT):
            p_up = price_bond_exact(sheet, y1 + bump, settle).dirty_price
            p_dn = price_bond_exact(sheet, y1 - bump, settle).dirty_price
            fd_mod = -(p_up - p_dn) / (Decimal("2") * bump * p1.dirty_price)
            fd_dv01 = fd_mod * p1.dirty_price * Decimal("0.0001")
        assert abs(risk.dv01 - fd_dv01) <= Decimal("1e-8")


@given(
    issue_date=st.dates(min_value=date(2018, 1, 1), max_value=date(2026, 12, 31)),
    years=st.integers(min_value=1, max_value=12),
    freq=st.sampled_from([1, 2, 4, 12]),
    coupon_bp=st.integers(min_value=0, max_value=1000),
    rate_bp=st.integers(min_value=-200, max_value=1200),
    spread_bp=st.integers(min_value=-200, max_value=500),
    dc=st.sampled_from(list(DayCountConvention)),
    day_offset=st.integers(min_value=0, max_value=4000),
)
def test_curve_flat_equivalence_i11_and_z_spread_round_trip(
    issue_date: date,
    years: int,
    freq: int,
    coupon_bp: int,
    rate_bp: int,
    spread_bp: int,
    dc: DayCountConvention,
    day_offset: int,
) -> None:
    """Invariant I11 (flat curve == yield pricing) and Z-spread round-trip."""
    try:
        maturity_date = date(issue_date.year + years, issue_date.month, issue_date.day)
    except ValueError:
        maturity_date = date(issue_date.year + years, issue_date.month, 28)

    y = Decimal(rate_bp) / Decimal(10000)
    spread = Decimal(spread_bp) / Decimal(10000)
    if Decimal("1") + y / Decimal(freq) <= Decimal("0"):
        return

    sheet = BondTermSheet(
        face_value=Decimal("100"),
        coupon_rate=Decimal(coupon_bp) / Decimal(10000),
        coupon_frequency=freq,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=dc,
    )
    total_days = (maturity_date - issue_date).days
    settle = issue_date + timedelta(days=day_offset % total_days)

    yp = price_bond_exact(sheet, y, settle)
    flat_periodic = ZeroCurve(
        points=[
            CurvePoint(tenor=Decimal("0.25"), zero_rate=y),
            CurvePoint(tenor=Decimal("10"), zero_rate=y),
        ],
        compounding="periodic",
    )
    cp = price_bond_curve_exact(sheet, flat_periodic, settle)
    assert abs(cp.dirty_price - yp.dirty_price) <= Decimal("1e-28")

    cont_curve = ZeroCurve(
        points=[
            CurvePoint(tenor=Decimal("0.5"), zero_rate=Decimal("0.03")),
            CurvePoint(tenor=Decimal("5"), zero_rate=Decimal("0.05")),
        ],
        compounding="continuous",
    )
    priced_s = price_bond_curve_exact(sheet, cont_curve, settle, z_spread=spread)
    solved = solve_z_spread(sheet, cont_curve, priced_s.clean_price, settle, price_type="clean")
    assert solved.converged is True
    assert abs(solved.z_spread - spread) <= Decimal("1e-10")


@given(
    items_params=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=10),
            st.sampled_from([1, 2, 4, 12]),
            st.integers(min_value=0, max_value=1000),
            st.integers(min_value=-200, max_value=1500),
            st.sampled_from(list(DayCountConvention)),
            st.integers(min_value=0, max_value=360),
        ),
        min_size=1,
        max_size=10,
    )
)
def test_batch_parity_invariant_i10(
    items_params: list[tuple[int, int, int, int, DayCountConvention, int]],
) -> None:
    """Invariant I10: NumPy vectorized batch matches Decimal reference within 1e-9 relative."""
    batch_inputs: list[BatchBondInput] = []
    issue = date(2023, 1, 15)

    for years, freq, cpn_bp, y_bp, dc, day_off in items_params:
        y = Decimal(y_bp) / Decimal(10000)
        if Decimal("1") + y / Decimal(freq) <= Decimal("0"):
            continue
        sheet = BondTermSheet(
            face_value=Decimal("100"),
            coupon_rate=Decimal(cpn_bp) / Decimal(10000),
            coupon_frequency=freq,
            issue_date=issue,
            maturity_date=date(issue.year + years, issue.month, issue.day),
            day_count=dc,
        )
        settle = issue + timedelta(days=day_off)
        batch_inputs.append(
            BatchBondInput(term_sheet=sheet, yield_to_maturity=y, settlement_date=settle)
        )

    results = price_batch(batch_inputs)
    for item, batch_res in zip(batch_inputs, results, strict=True):
        ref = price_bond_exact(item.term_sheet, item.yield_to_maturity, item.settlement_date)
        assert decimal_relative_error(ref.dirty_price, batch_res.dirty_price) <= 1e-9
        assert decimal_relative_error(ref.clean_price, batch_res.clean_price) <= 1e-9
        assert decimal_relative_error(ref.accrued_interest, batch_res.accrued_interest) <= 1e-9


@given(
    true_e=st.floats(min_value=-4.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    base_q=st.floats(min_value=10.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    prices=st.lists(
        st.floats(min_value=50.0, max_value=200.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=12,
        unique=True,
    ),
)
def test_elasticity_exact_power_law_property(
    true_e: float,
    base_q: float,
    prices: list[float],
) -> None:
    """Noiseless power-law observations recover exact elasticity, CI bounds, and R^2=1."""
    if max(prices) - min(prices) < 1e-3:
        return
    obs = [
        ElasticityObservation(price=p, quantity=base_q * ((p / 100.0) ** true_e))
        for p in prices
    ]
    r1 = estimate_elasticity(obs, target_price=100.0)
    r2 = estimate_elasticity(obs, target_price=100.0)
    assert r1 == r2
    assert abs(r1.elasticity - true_e) <= 1e-8
    assert r1.ci_95_low <= r1.elasticity <= r1.ci_95_high
    assert r1.r_squared >= 1.0 - 1e-8
