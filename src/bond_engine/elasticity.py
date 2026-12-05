"""Price elasticity of demand estimation, revenue analysis, and bond duration linkage."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from bond_engine.models import (
    BondYieldShockResponse,
    ElasticityObservation,
    ElasticityReport,
)

_MIN_OBSERVATIONS = 3
_VARIANCE_EPS = 1e-15
_UNIT_ELASTIC_EPS = 1e-9
_MODIFIED_Z_THRESHOLD = 3.5


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta function (Lentz method)."""
    max_iter = 200
    eps = 3e-15
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_critical_95(df: int) -> float:
    """Compute exact two-sided 95% Student's t critical value t_{0.975, df}."""
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    if df > 100_000:
        # Asymptotic normal quantile z_{0.975}
        return 1.959963984540054

    a = df / 2.0
    b = 0.5
    target = 0.05  # Two-sided tail probability P(|T| > t) = I_x(df/2, 1/2)

    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = _regularized_incomplete_beta(a, b, mid)
        if val < target:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    return math.sqrt(df * (1.0 - x) / x)


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Compute midpoint arc elasticity between two positive (price, quantity) points."""
    for name, val in (("p1", p1), ("q1", q1), ("p2", p2), ("q2", q2)):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive (> 0), got {val}")
    if math.isclose(p1, p2, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("Cannot compute arc elasticity when p1 == p2 (zero price change)")

    pct_q = (q2 - q1) / (0.5 * (q1 + q2))
    pct_p = (p2 - p1) / (0.5 * (p1 + p2))
    return pct_q / pct_p


def classify_elasticity(elasticity: float) -> str:
    """Classify demand as 'elastic' (|E| > 1), 'inelastic' (|E| < 1), or 'unit_elastic'."""
    abs_e = abs(elasticity)
    if abs(abs_e - 1.0) <= _UNIT_ELASTIC_EPS:
        return "unit_elastic"
    return "elastic" if abs_e > 1.0 else "inelastic"


def revenue_direction_on_price_increase(elasticity: float) -> str:
    """Return whether increasing price 'helps', 'hurts', or is 'neutral' for total revenue."""
    marginal_factor = 1.0 + elasticity
    if abs(marginal_factor) <= _UNIT_ELASTIC_EPS:
        return "neutral"
    return "helps" if marginal_factor > 0.0 else "hurts"


def generate_synthetic_observations(
    n: int = 20,
    base_price: float = 100.0,
    base_quantity: float = 1000.0,
    true_elasticity: float = -1.5,
    noise_std: float = 0.02,
    seed: int = 42,
) -> list[ElasticityObservation]:
    """Generate deterministic synthetic (price, quantity) observations using a documented seed."""
    if n < _MIN_OBSERVATIONS:
        raise ValueError(f"n must be >= {_MIN_OBSERVATIONS}, got {n}")
    if base_price <= 0.0 or base_quantity <= 0.0:
        raise ValueError("base_price and base_quantity must be strictly positive")
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")

    rng = np.random.default_rng(seed)
    prices = np.linspace(0.85 * base_price, 1.15 * base_price, n, dtype=np.float64)
    log_q = (
        math.log(base_quantity)
        + true_elasticity * np.log(prices / base_price)
        + rng.normal(0.0, noise_std, size=n)
    )
    quantities = np.exp(log_q)
    return [
        ElasticityObservation(price=float(p), quantity=float(q))
        for p, q in zip(prices, quantities, strict=True)
    ]


def _detect_outlier_indices(residuals: np.ndarray) -> list[int]:
    """Identify residual outliers using modified Z-score (> 3.5) when n >= 4."""
    if len(residuals) < 4:
        return []
    median_r = float(np.median(residuals))
    abs_dev = np.abs(residuals - median_r)
    mad = float(np.median(abs_dev))
    if mad <= 1e-15:
        return []
    mod_z = 0.6745 * (residuals - median_r) / mad
    return [int(idx) for idx in np.where(np.abs(mod_z) > _MODIFIED_Z_THRESHOLD)[0]]


def _fit_log_log_ols(
    log_p: np.ndarray,
    log_q: np.ndarray,
) -> tuple[float, float, float, float, float, float, np.ndarray]:
    """Fit ln(Q) = a + E * ln(P) via OLS and return E, a, SE, ci_low, ci_high, R^2, residuals."""
    n = len(log_p)
    if n < _MIN_OBSERVATIONS:
        raise ValueError(f"At least {_MIN_OBSERVATIONS} observations are required, got {n}")

    x_bar = float(np.mean(log_p))
    y_bar = float(np.mean(log_q))
    dx = log_p - x_bar
    dy = log_q - y_bar

    s_xx = float(np.dot(dx, dx))
    if s_xx <= _VARIANCE_EPS:
        raise ValueError("Prices have zero variance; cannot estimate elasticity")

    s_xy = float(np.dot(dx, dy))
    s_yy = float(np.dot(dy, dy))

    slope = s_xy / s_xx
    intercept = y_bar - slope * x_bar
    residuals = log_q - (intercept + slope * log_p)
    sse = float(np.dot(residuals, residuals))

    df = n - 2
    s_sq = sse / df
    se = math.sqrt(max(0.0, s_sq / s_xx))
    t_crit = student_t_critical_95(df)
    ci_low = slope - t_crit * se
    ci_high = slope + t_crit * se

    if s_yy <= _VARIANCE_EPS:
        r_squared = 1.0 if sse <= _VARIANCE_EPS else 0.0
    else:
        r_squared = max(0.0, min(1.0, 1.0 - sse / s_yy))

    return slope, intercept, se, ci_low, ci_high, r_squared, residuals


def link_yield_change_to_demand(
    elasticity: float,
    modified_duration: float,
    delta_yield: float,
    base_price: float | None = None,
    base_quantity: float | None = None,
    convexity: float = 0.0,
) -> BondYieldShockResponse:
    """Translate a yield shock into a bond price change (via duration) and quantity response."""
    if not math.isfinite(modified_duration) or modified_duration < 0.0:
        raise ValueError("modified_duration must be finite and non-negative")
    if not math.isfinite(delta_yield):
        raise ValueError("delta_yield must be finite")
    if not math.isfinite(convexity):
        raise ValueError("convexity must be finite")

    pct_price_change = -modified_duration * delta_yield + 0.5 * convexity * (delta_yield**2)
    if 1.0 + pct_price_change <= 0.0:
        raise ValueError("Yield shock implies non-positive bond price (1 + dP/P <= 0)")

    pct_quantity_change = ((1.0 + pct_price_change) ** elasticity) - 1.0

    projected_price: float | None = None
    projected_quantity: float | None = None
    projected_revenue: float | None = None
    if base_price is not None:
        if base_price <= 0.0 or not math.isfinite(base_price):
            raise ValueError("base_price must be positive and finite")
        projected_price = base_price * (1.0 + pct_price_change)
    if base_quantity is not None:
        if base_quantity <= 0.0 or not math.isfinite(base_quantity):
            raise ValueError("base_quantity must be positive and finite")
        projected_quantity = base_quantity * (1.0 + pct_quantity_change)
    if projected_price is not None and projected_quantity is not None:
        projected_revenue = projected_price * projected_quantity

    return BondYieldShockResponse(
        delta_yield=delta_yield,
        modified_duration=modified_duration,
        pct_price_change=pct_price_change,
        pct_quantity_change=pct_quantity_change,
        projected_price=projected_price,
        projected_quantity=projected_quantity,
        projected_revenue=projected_revenue,
    )


def estimate_elasticity(
    observations: Sequence[ElasticityObservation],
    target_price: float | None = None,
    exclude_outliers: bool = False,
    modified_duration: float | None = None,
    delta_yield: float | None = None,
    convexity: float = 0.0,
) -> ElasticityReport:
    """Estimate price elasticity of demand from (price, quantity) observations via log-log OLS."""
    n_obs = len(observations)
    if n_obs < _MIN_OBSERVATIONS:
        raise ValueError(
            f"At least {_MIN_OBSERVATIONS} observations are required, got {n_obs}"
        )

    prices = np.array([obs.price for obs in observations], dtype=np.float64)
    quantities = np.array([obs.quantity for obs in observations], dtype=np.float64)
    if np.any(prices <= 0.0) or np.any(quantities <= 0.0):
        raise ValueError("All prices and quantities must be strictly positive")

    log_p = np.log(prices)
    log_q = np.log(quantities)

    slope, intercept, se, ci_low, ci_high, r2, residuals = _fit_log_log_ols(log_p, log_q)
    outlier_indices = _detect_outlier_indices(residuals)

    used_prices = prices
    used_quantities = quantities
    if exclude_outliers and outlier_indices:
        keep_mask = np.ones(n_obs, dtype=bool)
        keep_mask[outlier_indices] = False
        if int(np.sum(keep_mask)) < _MIN_OBSERVATIONS:
            raise ValueError(
                "Fewer than 3 observations remain after excluding outliers"
            )
        used_prices = prices[keep_mask]
        used_quantities = quantities[keep_mask]
        slope, intercept, se, ci_low, ci_high, r2, _ = _fit_log_log_ols(
            np.log(used_prices),
            np.log(used_quantities),
        )

    min_idx = int(np.argmin(used_prices))
    max_idx = int(np.argmax(used_prices))
    arc_e = arc_elasticity(
        float(used_prices[min_idx]),
        float(used_quantities[min_idx]),
        float(used_prices[max_idx]),
        float(used_quantities[max_idx]),
    )

    eval_price = float(np.mean(used_prices)) if target_price is None else float(target_price)
    if not math.isfinite(eval_price) or eval_price <= 0.0:
        raise ValueError(f"target_price must be finite and strictly positive, got {eval_price}")

    expected_qty = math.exp(intercept + slope * math.log(eval_price))
    expected_rev = eval_price * expected_qty

    bond_resp: BondYieldShockResponse | None = None
    if modified_duration is not None or delta_yield is not None:
        if modified_duration is None or delta_yield is None:
            raise ValueError("Both modified_duration and delta_yield must be provided together")
        bond_resp = link_yield_change_to_demand(
            elasticity=slope,
            modified_duration=modified_duration,
            delta_yield=delta_yield,
            base_price=eval_price,
            base_quantity=expected_qty,
            convexity=convexity,
        )

    return ElasticityReport(
        n_observations=n_obs,
        n_used=len(used_prices),
        elasticity=slope,
        intercept=intercept,
        standard_error=se,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        r_squared=r2,
        arc_elasticity=arc_e,
        classification=classify_elasticity(slope),
        outlier_indices=outlier_indices,
        target_price=eval_price,
        expected_quantity=expected_qty,
        expected_revenue=expected_rev,
        revenue_direction_on_price_increase=revenue_direction_on_price_increase(slope),
        bond_response=bond_resp,
    )
