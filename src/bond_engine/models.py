"""Pydantic v2 term sheet, schedule, and validation models."""

from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal, localcontext
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from bond_engine.calendar import (
    BusinessDayConvention,
    ensure_pure_date,
    normalize_business_day_convention,
)
from bond_engine.daycount import DECIMAL_CONTEXT, DayCountConvention, normalize_day_count

_ALLOWED_FREQUENCIES = frozenset({1, 2, 4, 12})
_AMORT_SUM_TOLERANCE = Decimal("1e-9")
_MAX_BOND_HORIZON_DAYS = 366 * 200  # Allow up to 200-year bonds while preventing schedule DoS


def _parse_pure_date(value: Any) -> date:
    """Validate and parse a date-only input, rejecting datetimes and time components."""
    if isinstance(value, datetime):
        raise ValueError("datetime with time component is not allowed; provide YYYY-MM-DD date")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if any(ch in stripped for ch in ("T", "t", " ", ":")):
            raise ValueError(f"Invalid date {value!r}: time/timezone components are not allowed")
        return date.fromisoformat(stripped)
    raise ValueError(f"Invalid date value: {value!r}")


def _parse_finite_decimal(value: Any) -> Decimal:
    """Parse an int, str, finite float, or finite Decimal into a Decimal."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid Decimal")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty string is not a valid Decimal")
        dec = Decimal(stripped)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float is not allowed")
        dec = Decimal(str(value))
    else:
        raise ValueError(f"Invalid Decimal value: {value!r}")

    if not dec.is_finite():
        raise ValueError("Non-finite Decimal (NaN or Infinity) is not allowed")
    return dec


def _parse_day_count(value: Any) -> DayCountConvention:
    """Validate and normalize day-count convention inputs."""
    return normalize_day_count(value)


def _parse_bdc(value: Any) -> BusinessDayConvention:
    """Validate and normalize business-day convention inputs."""
    return normalize_business_day_convention(value)


def _parse_finite_float(value: Any) -> float:
    """Parse a finite float, rejecting booleans and NaN/Infinity."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid float")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float value: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError("Non-finite float (NaN or Infinity) is not allowed")
    return num


PureDate = Annotated[date, BeforeValidator(_parse_pure_date)]
FiniteDecimal = Annotated[Decimal, BeforeValidator(_parse_finite_decimal)]
FiniteFloat = Annotated[float, BeforeValidator(_parse_finite_float)]
DayCountField = Annotated[DayCountConvention, BeforeValidator(_parse_day_count)]
BusinessDayField = Annotated[BusinessDayConvention, BeforeValidator(_parse_bdc)]


class AmortizationEntry(BaseModel):
    """Single principal amortization event specifying date and fraction of principal."""

    model_config = ConfigDict(frozen=True)

    date: PureDate
    principal_fraction: FiniteDecimal

    @field_validator("principal_fraction")
    @classmethod
    def _validate_fraction(cls, v: Decimal) -> Decimal:
        if v <= Decimal("0") or v > Decimal("1"):
            raise ValueError("principal_fraction must be in (0, 1]")
        return v


class BondTermSheet(BaseModel):
    """Validated fixed-rate or zero-coupon bond term sheet."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    face_value: FiniteDecimal = Decimal("100")
    coupon_rate: FiniteDecimal
    coupon_frequency: int
    issue_date: PureDate
    first_coupon_date: PureDate | None = None
    maturity_date: PureDate
    day_count: DayCountField
    business_day_convention: BusinessDayField = BusinessDayConvention.NONE
    end_of_month: bool = False
    holidays: list[PureDate] = Field(default_factory=list)
    amortization: list[AmortizationEntry] | None = None
    redemption_value: FiniteDecimal | None = None

    @field_validator("face_value")
    @classmethod
    def _validate_face_value(cls, v: Decimal) -> Decimal:
        if v <= Decimal("0"):
            raise ValueError("face_value must be strictly positive (> 0)")
        return v

    @field_validator("coupon_rate")
    @classmethod
    def _validate_coupon_rate(cls, v: Decimal) -> Decimal:
        if v < Decimal("0"):
            raise ValueError("coupon_rate must be non-negative (>= 0)")
        return v

    @field_validator("coupon_frequency", mode="before")
    @classmethod
    def _reject_bool_frequency(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("coupon_frequency cannot be a boolean")
        return v

    @field_validator("coupon_frequency")
    @classmethod
    def _validate_frequency(cls, v: int) -> int:
        if v not in _ALLOWED_FREQUENCIES:
            raise ValueError(
                f"coupon_frequency must be one of {sorted(_ALLOWED_FREQUENCIES)}, got {v!r}"
            )
        return v

    @field_validator("redemption_value")
    @classmethod
    def _validate_redemption_value(cls, v: Decimal | None) -> Decimal | None:
        if v is not None and v <= Decimal("0"):
            raise ValueError("redemption_value must be strictly positive (> 0)")
        return v

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if (self.maturity_date - self.issue_date).days > _MAX_BOND_HORIZON_DAYS:
            raise ValueError("Bond maturity horizon cannot exceed 200 years")

        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise ValueError(
                "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date"
            )

        if self.redemption_value is None:
            object.__setattr__(self, "redemption_value", self.face_value)

        if self.amortization is not None:
            if len(self.amortization) == 0:
                raise ValueError("amortization list cannot be empty when provided")

            seen_dates: set[date] = set()
            with localcontext(DECIMAL_CONTEXT):
                total_fraction = Decimal("0")
                for entry in self.amortization:
                    if not (self.issue_date < entry.date <= self.maturity_date):
                        raise ValueError(
                            f"Amortization date {entry.date.isoformat()} must satisfy "
                            "issue_date < date <= maturity_date"
                        )
                    if entry.date in seen_dates:
                        raise ValueError(
                            f"Duplicate amortization date: {entry.date.isoformat()}"
                        )
                    seen_dates.add(entry.date)
                    total_fraction += entry.principal_fraction

                if abs(total_fraction - Decimal("1")) > _AMORT_SUM_TOLERANCE:
                    raise ValueError(
                        "amortization principal_fraction values must sum to 1, "
                        f"got {total_fraction}"
                    )

            sorted_amort = sorted(self.amortization, key=lambda e: e.date)
            object.__setattr__(self, "amortization", sorted_amort)

        return self

    @property
    def effective_redemption_value(self) -> Decimal:
        """Return redemption_value (guaranteed non-None after validation)."""
        if self.redemption_value is None:
            raise ValueError("redemption_value is not initialized")
        return self.redemption_value


class CashFlowRow(BaseModel):
    """Single cash-flow row in a bond's deterministic schedule."""

    model_config = ConfigDict(frozen=True)

    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount: Decimal
    principal_amount: Decimal
    total: Decimal
    outstanding_principal: Decimal


class CashFlowSchedule(BaseModel):
    """Full cash-flow schedule and totals for a bond."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    rows: list[CashFlowRow]
    total_coupons: Decimal
    total_principal: Decimal
    total_cash_flow: Decimal


class PricingResult(BaseModel):
    """Bond pricing breakdown quoted both per actual face value and per 100 face."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    settlement_date: date
    yield_to_maturity: Decimal
    accrued_interest: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued_per_100: Decimal
    clean_per_100: Decimal
    dirty_per_100: Decimal


class YieldResult(BaseModel):
    """Output from the yield-to-maturity solver."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    settlement_date: date
    yield_to_maturity: Decimal
    iterations: int
    converged: bool
    dirty_price: Decimal
    clean_price: Decimal


class RiskMetrics(BaseModel):
    """Analytic interest-rate risk metrics for a bond."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    settlement_date: date
    yield_to_maturity: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    dv01_per_100: Decimal


def _normalize_interpolation(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Unsupported interpolation method: {value!r}")
    key = value.strip().lower().replace("-", "_")
    if key not in {"linear", "log_linear"}:
        raise ValueError(f"Unsupported interpolation method: {value!r}")
    return key


def _normalize_compounding(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Unsupported compounding convention: {value!r}")
    key = value.strip().lower()
    if key not in {"continuous", "periodic"}:
        raise ValueError(f"Unsupported compounding convention: {value!r}")
    return key


class CurvePoint(BaseModel):
    """Single tenor/zero-rate knot on a yield curve."""

    model_config = ConfigDict(frozen=True)

    tenor: FiniteDecimal
    zero_rate: FiniteDecimal

    @field_validator("tenor")
    @classmethod
    def _validate_tenor(cls, v: Decimal) -> Decimal:
        if v < Decimal("0"):
            raise ValueError("tenor must be non-negative (>= 0)")
        return v


class ZeroCurve(BaseModel):
    """Zero-rate curve with linear or log-linear DF interpolation and flat extrapolation."""

    model_config = ConfigDict(frozen=True)

    points: list[CurvePoint]
    interpolation: Annotated[str, BeforeValidator(_normalize_interpolation)] = "linear"
    compounding: Annotated[str, BeforeValidator(_normalize_compounding)] = "continuous"

    @model_validator(mode="after")
    def _validate_points(self) -> ZeroCurve:
        if not self.points:
            raise ValueError("curve points cannot be empty")
        seen_tenors: set[Decimal] = set()
        for pt in self.points:
            if pt.tenor in seen_tenors:
                raise ValueError(f"Duplicate tenor in curve: {pt.tenor}")
            seen_tenors.add(pt.tenor)
        sorted_pts = sorted(self.points, key=lambda p: p.tenor)
        object.__setattr__(self, "points", sorted_pts)
        return self


class CurvePricingResult(BaseModel):
    """Curve-based bond pricing result with optional Z-spread."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    settlement_date: date
    z_spread: Decimal
    accrued_interest: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued_per_100: Decimal
    clean_per_100: Decimal
    dirty_per_100: Decimal


class ZSpreadResult(BaseModel):
    """Output from the Z-spread solver."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    settlement_date: date
    z_spread: Decimal
    iterations: int
    converged: bool
    dirty_price: Decimal
    clean_price: Decimal


class BatchBondInput(BaseModel):
    """Single bond pricing request item inside a batch."""

    model_config = ConfigDict(frozen=True)

    term_sheet: BondTermSheet
    yield_to_maturity: FiniteDecimal
    settlement_date: PureDate

    @model_validator(mode="after")
    def _validate_item(self) -> BatchBondInput:
        validate_settlement_date(self.term_sheet, self.settlement_date)
        with localcontext(DECIMAL_CONTEXT):
            base = Decimal("1") + (
                self.yield_to_maturity / Decimal(self.term_sheet.coupon_frequency)
            )
            if base <= Decimal("0"):
                raise ValueError(
                    f"Invalid yield {self.yield_to_maturity}: "
                    "compounding factor 1 + y/f must be > 0"
                )
        return self


class BatchPricingResult(BaseModel):
    """Fast-path float64 batch pricing output for a single bond."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    settlement_date: date
    yield_to_maturity: float
    accrued_interest: float
    clean_price: float
    dirty_price: float
    accrued_per_100: float
    clean_per_100: float
    dirty_per_100: float


class ElasticityObservation(BaseModel):
    """Single observed (price, quantity) demand data point."""

    model_config = ConfigDict(frozen=True)

    price: float
    quantity: float

    @field_validator("price", "quantity", mode="before")
    @classmethod
    def _reject_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Boolean is not a valid price or quantity")
        return v

    @field_validator("price", "quantity")
    @classmethod
    def _validate_positive_finite(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError("price and quantity must be finite and strictly positive (> 0)")
        return float(v)


class BondYieldShockResponse(BaseModel):
    """Projected price and quantity response to a bond yield shock."""

    model_config = ConfigDict(frozen=True)

    delta_yield: float
    modified_duration: float
    pct_price_change: float
    pct_quantity_change: float
    projected_price: float | None = None
    projected_quantity: float | None = None
    projected_revenue: float | None = None


class ElasticityReport(BaseModel):
    """Price elasticity estimation, diagnostics, revenue view, and bond linkage."""

    model_config = ConfigDict(frozen=True)

    n_observations: int
    n_used: int
    elasticity: float
    intercept: float
    standard_error: float
    ci_95_low: float
    ci_95_high: float
    r_squared: float
    arc_elasticity: float
    classification: str
    outlier_indices: list[int]
    target_price: float
    expected_quantity: float
    expected_revenue: float
    revenue_direction_on_price_increase: str
    bond_response: BondYieldShockResponse | None = None


def validate_settlement_date(term_sheet: BondTermSheet, settlement_date: date) -> date:
    """Validate that settlement_date is a pure date in [issue_date, maturity_date)."""
    ensure_pure_date(settlement_date, "settlement_date")
    if settlement_date < term_sheet.issue_date:
        raise ValueError(
            f"settlement_date ({settlement_date.isoformat()}) cannot be before "
            f"issue_date ({term_sheet.issue_date.isoformat()})"
        )
    if settlement_date >= term_sheet.maturity_date:
        raise ValueError(
            f"settlement_date ({settlement_date.isoformat()}) must be strictly before "
            f"maturity_date ({term_sheet.maturity_date.isoformat()})"
        )
    return settlement_date
