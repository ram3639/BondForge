"""FastAPI application exposing BondForge pricing, risk, curve, batch, and elasticity APIs."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bond_engine.batch import price_batch
from bond_engine.curve import price_bond_curve, solve_z_spread
from bond_engine.daycount import DECIMAL_CONTEXT
from bond_engine.elasticity import estimate_elasticity, generate_synthetic_observations
from bond_engine.models import (
    BatchBondInput,
    BatchPricingResult,
    BondTermSheet,
    CashFlowSchedule,
    ElasticityObservation,
    ElasticityReport,
    FiniteDecimal,
    FiniteFloat,
    PricingResult,
    PureDate,
    RiskMetrics,
    YieldResult,
    ZeroCurve,
    validate_settlement_date,
)
from bond_engine.pricing import price_bond
from bond_engine.risk import compute_risk
from bond_engine.schedule import generate_schedule
from bond_engine.yield_solver import solve_yield

app = FastAPI(
    title="BondForge — Yubi High-Precision Bond Pricing Engine",
    version="1.0.0",
    description=(
        "Deterministic bond pricing, cash-flow scheduling, yield solving, risk metrics, "
        "curve analytics, vectorized batch pricing, and price elasticity estimation. "
        "Reference-path numeric outputs are returned as Decimal strings; batch outputs "
        "are returned as IEEE-754 floats."
    ),
)


@app.exception_handler(ValueError)
async def _value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
    """Convert domain validation ValueErrors into structured HTTP 422 responses."""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(ArithmeticError)
async def _arithmetic_error_handler(_request: Request, _exc: ArithmeticError) -> JSONResponse:
    """Convert numeric overflow/invalid-operation errors into HTTP 422 without leaking traces."""
    return JSONResponse(
        status_code=422,
        content={"detail": "Numeric input out of supported computational range"},
    )


class HealthResponse(BaseModel):
    """Liveness response."""

    model_config = ConfigDict(frozen=True)

    status: str
    service: str
    version: str


class PriceRequest(BaseModel):
    """Request payload for POST /v1/price and POST /v1/risk."""

    model_config = ConfigDict(frozen=True)

    term_sheet: BondTermSheet
    yield_to_maturity: FiniteDecimal
    settlement_date: PureDate

    @model_validator(mode="after")
    def _validate_request(self) -> PriceRequest:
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


class YieldRequest(BaseModel):
    """Request payload for POST /v1/yield."""

    model_config = ConfigDict(frozen=True)

    term_sheet: BondTermSheet
    price: FiniteDecimal
    settlement_date: PureDate
    price_type: Literal["clean", "dirty"] = "clean"
    is_per_100: bool = False
    tolerance: FiniteDecimal = Decimal("1e-12")
    max_iterations: int = Field(default=100, ge=1, le=1000)

    @model_validator(mode="after")
    def _validate_request(self) -> YieldRequest:
        validate_settlement_date(self.term_sheet, self.settlement_date)
        if self.tolerance <= Decimal("0"):
            raise ValueError("tolerance must be strictly positive")
        return self


class CurvePriceRequest(BaseModel):
    """Request payload for POST /v1/price/curve."""

    model_config = ConfigDict(frozen=True)

    term_sheet: BondTermSheet
    curve: ZeroCurve
    settlement_date: PureDate
    z_spread: FiniteDecimal = Decimal("0")
    target_price: FiniteDecimal | None = None
    price_type: Literal["clean", "dirty"] = "clean"
    is_per_100: bool = False

    @model_validator(mode="after")
    def _validate_request(self) -> CurvePriceRequest:
        validate_settlement_date(self.term_sheet, self.settlement_date)
        return self


class CurvePriceResponse(BaseModel):
    """Response payload for POST /v1/price/curve."""

    model_config = ConfigDict(frozen=True)

    isin: str | None = None
    settlement_date: PureDate
    z_spread: Decimal
    accrued_interest: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued_per_100: Decimal
    clean_per_100: Decimal
    dirty_per_100: Decimal
    z_spread_iterations: int | None = None
    z_spread_converged: bool | None = None


class BatchPriceRequest(BaseModel):
    """Request payload for POST /v1/price/batch."""

    model_config = ConfigDict(frozen=True)

    items: list[BatchBondInput]


class BatchPriceResponse(BaseModel):
    """Response payload for POST /v1/price/batch."""

    model_config = ConfigDict(frozen=True)

    count: int
    results: list[BatchPricingResult]


class ElasticityRequest(BaseModel):
    """Request payload for POST /v1/elasticity."""

    model_config = ConfigDict(frozen=True)

    observations: list[ElasticityObservation] | None = Field(default=None, max_length=50_000)
    synthetic_seed: int | None = Field(default=None, ge=0)
    synthetic_n: int = Field(default=20, ge=3, le=10_000)
    target_price: FiniteFloat | None = None
    exclude_outliers: bool = False
    modified_duration: FiniteFloat | None = None
    delta_yield: FiniteFloat | None = None
    convexity: FiniteFloat = 0.0


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check endpoint."""
    return HealthResponse(status="ok", service="BondForge", version="1.0.0")


@app.post("/v1/schedule", response_model=CashFlowSchedule)
def schedule_endpoint(term_sheet: BondTermSheet) -> CashFlowSchedule:
    """Generate the full deterministic cash-flow schedule for a bond term sheet."""
    return generate_schedule(term_sheet)


@app.post("/v1/price", response_model=PricingResult)
def price_endpoint(req: PriceRequest) -> PricingResult:
    """Price a bond at a yield and settlement date using the Decimal reference path."""
    return price_bond(req.term_sheet, req.yield_to_maturity, req.settlement_date)


@app.post("/v1/yield", response_model=YieldResult)
def yield_endpoint(req: YieldRequest) -> YieldResult:
    """Solve annualized yield-to-maturity from a clean or dirty price."""
    return solve_yield(
        req.term_sheet,
        req.price,
        req.settlement_date,
        price_type=req.price_type,
        is_per_100=req.is_per_100,
        tolerance=req.tolerance,
        max_iterations=req.max_iterations,
    )


@app.post("/v1/risk", response_model=RiskMetrics)
def risk_endpoint(req: PriceRequest) -> RiskMetrics:
    """Compute Macaulay duration, modified duration, convexity, and DV01."""
    return compute_risk(req.term_sheet, req.yield_to_maturity, req.settlement_date)


@app.post("/v1/price/curve", response_model=CurvePriceResponse)
def curve_price_endpoint(req: CurvePriceRequest) -> CurvePriceResponse:
    """Price a bond against a zero curve, optionally solving for Z-spread from target_price."""
    iterations: int | None = None
    converged: bool | None = None
    effective_spread = req.z_spread

    if req.target_price is not None:
        solved = solve_z_spread(
            req.term_sheet,
            req.curve,
            req.target_price,
            req.settlement_date,
            price_type=req.price_type,
            is_per_100=req.is_per_100,
        )
        effective_spread = solved.z_spread
        iterations = solved.iterations
        converged = solved.converged

    priced = price_bond_curve(
        req.term_sheet,
        req.curve,
        req.settlement_date,
        z_spread=effective_spread,
    )
    return CurvePriceResponse(
        isin=priced.isin,
        settlement_date=priced.settlement_date,
        z_spread=priced.z_spread,
        accrued_interest=priced.accrued_interest,
        clean_price=priced.clean_price,
        dirty_price=priced.dirty_price,
        accrued_per_100=priced.accrued_per_100,
        clean_per_100=priced.clean_per_100,
        dirty_per_100=priced.dirty_per_100,
        z_spread_iterations=iterations,
        z_spread_converged=converged,
    )


@app.post("/v1/price/batch", response_model=BatchPriceResponse)
def batch_price_endpoint(req: BatchPriceRequest) -> BatchPriceResponse:
    """Price a batch of bonds via the vectorized NumPy fast path."""
    results = price_batch(req.items)
    return BatchPriceResponse(count=len(results), results=results)


@app.post("/v1/elasticity", response_model=ElasticityReport)
def elasticity_endpoint(req: ElasticityRequest) -> ElasticityReport:
    """Estimate price elasticity of demand and optional bond yield-shock quantity response."""
    if req.observations is not None:
        obs = req.observations
    elif req.synthetic_seed is not None:
        obs = generate_synthetic_observations(n=req.synthetic_n, seed=req.synthetic_seed)
    else:
        raise ValueError("Provide either observations or synthetic_seed")

    return estimate_elasticity(
        observations=obs,
        target_price=req.target_price,
        exclude_outliers=req.exclude_outliers,
        modified_duration=req.modified_duration,
        delta_yield=req.delta_yield,
        convexity=req.convexity,
    )
