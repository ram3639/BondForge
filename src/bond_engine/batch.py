"""Vectorized NumPy high-throughput batch pricing engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from bond_engine.models import BatchBondInput, BatchPricingResult, BondTermSheet
from bond_engine.pricing import remaining_cash_flows_with_exponents

DEFAULT_CHUNK_SIZE = 100_000


@dataclass(frozen=True, slots=True)
class BatchMatrices:
    """Pre-built padded float64 cash-flow matrices for vectorized batch pricing."""

    cash_flows: NDArray[np.float64]
    exponents: NDArray[np.float64]
    yields: NDArray[np.float64]
    frequencies: NDArray[np.float64]
    accrued: NDArray[np.float64]
    face_values: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BatchArrayResult:
    """Vectorized float64 pricing outputs for a batch of bonds."""

    dirty: NDArray[np.float64]
    clean: NDArray[np.float64]
    accrued: NDArray[np.float64]
    dirty_per_100: NDArray[np.float64]
    clean_per_100: NDArray[np.float64]
    accrued_per_100: NDArray[np.float64]


def _schedule_cache_key(term_sheet: BondTermSheet, settlement_date: date) -> tuple[object, ...]:
    """Build a deterministic hashable key for a (term_sheet, settlement_date) pair."""
    amort_key = (
        tuple((a.date, a.principal_fraction) for a in term_sheet.amortization)
        if term_sheet.amortization is not None
        else None
    )
    return (
        term_sheet.face_value,
        term_sheet.coupon_rate,
        term_sheet.coupon_frequency,
        term_sheet.issue_date,
        term_sheet.first_coupon_date,
        term_sheet.maturity_date,
        term_sheet.day_count,
        term_sheet.business_day_convention,
        term_sheet.end_of_month,
        tuple(term_sheet.holidays),
        amort_key,
        term_sheet.effective_redemption_value,
        settlement_date,
    )


def prepare_batch_matrices(items: Sequence[BatchBondInput]) -> BatchMatrices:
    """Convert heterogeneous bond pricing inputs into padded float64 cash-flow matrices."""
    n = len(items)
    if n == 0:
        empty_2d = np.zeros((0, 0), dtype=np.float64)
        empty_1d = np.zeros((0,), dtype=np.float64)
        return BatchMatrices(
            cash_flows=empty_2d,
            exponents=empty_2d,
            yields=empty_1d,
            frequencies=empty_1d,
            accrued=empty_1d,
            face_values=empty_1d,
        )

    cache: dict[tuple[object, ...], tuple[float, list[tuple[float, float]]]] = {}
    extracted: list[tuple[float, list[tuple[float, float]]]] = []
    max_flows = 0

    for item in items:
        key = _schedule_cache_key(item.term_sheet, item.settlement_date)
        cached = cache.get(key)
        if cached is None:
            acc_dec, flows_dec = remaining_cash_flows_with_exponents(
                item.term_sheet,
                item.settlement_date,
            )
            cached = (
                float(acc_dec),
                [(float(exp), float(cf)) for exp, cf in flows_dec],
            )
            cache[key] = cached
        extracted.append(cached)
        if len(cached[1]) > max_flows:
            max_flows = len(cached[1])

    cf_mat = np.zeros((n, max_flows), dtype=np.float64)
    exp_mat = np.zeros((n, max_flows), dtype=np.float64)
    yields_arr = np.empty(n, dtype=np.float64)
    freqs_arr = np.empty(n, dtype=np.float64)
    accrued_arr = np.empty(n, dtype=np.float64)
    face_arr = np.empty(n, dtype=np.float64)

    for idx, (item, (acc_val, flow_list)) in enumerate(zip(items, extracted, strict=True)):
        yields_arr[idx] = float(item.yield_to_maturity)
        freqs_arr[idx] = float(item.term_sheet.coupon_frequency)
        accrued_arr[idx] = acc_val
        face_arr[idx] = float(item.term_sheet.face_value)
        for jdx, (exp_val, cf_val) in enumerate(flow_list):
            exp_mat[idx, jdx] = exp_val
            cf_mat[idx, jdx] = cf_val

    return BatchMatrices(
        cash_flows=cf_mat,
        exponents=exp_mat,
        yields=yields_arr,
        frequencies=freqs_arr,
        accrued=accrued_arr,
        face_values=face_arr,
    )


def price_batch_vectorized(
    matrices: BatchMatrices,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchArrayResult:
    """Price pre-built padded cash-flow matrices in chunks using vectorized NumPy float64."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    n = matrices.yields.shape[0]
    if matrices.cash_flows.shape != matrices.exponents.shape:
        raise ValueError("cash_flows and exponents matrices must have identical shape")
    if matrices.cash_flows.ndim != 2 or matrices.cash_flows.shape[0] != n:
        raise ValueError("cash_flows must be a 2D array with row count matching yields")
    if (
        matrices.frequencies.shape != (n,)
        or matrices.accrued.shape != (n,)
        or matrices.face_values.shape != (n,)
    ):
        raise ValueError("frequencies, accrued, and face_values must match yields length")

    if n == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return BatchArrayResult(
            dirty=empty,
            clean=empty,
            accrued=empty,
            dirty_per_100=empty,
            clean_per_100=empty,
            accrued_per_100=empty,
        )

    dirty_out = np.empty(n, dtype=np.float64)
    accrued_out = np.asarray(matrices.accrued, dtype=np.float64)
    face_arr = np.asarray(matrices.face_values, dtype=np.float64)

    if np.any(face_arr <= 0.0) or not np.all(np.isfinite(face_arr)):
        raise ValueError("All face_values must be finite and strictly positive")
    if np.any(matrices.frequencies <= 0.0) or not np.all(np.isfinite(matrices.frequencies)):
        raise ValueError("All frequencies must be finite and strictly positive")
    if not np.all(np.isfinite(matrices.yields)):
        raise ValueError("All yields must be finite")

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        base = 1.0 + matrices.yields[start:end] / matrices.frequencies[start:end]
        if np.any(base <= 0.0):
            raise ValueError("All bonds must satisfy 1 + yield / frequency > 0")

        log_base = np.log(base)[:, None]
        df = np.exp(-matrices.exponents[start:end] * log_base)
        dirty_out[start:end] = np.einsum("ij,ij->i", matrices.cash_flows[start:end], df)

    clean_out = dirty_out - accrued_out
    scale = 100.0 / face_arr
    return BatchArrayResult(
        dirty=dirty_out,
        clean=clean_out,
        accrued=accrued_out,
        dirty_per_100=dirty_out * scale,
        clean_per_100=clean_out * scale,
        accrued_per_100=accrued_out * scale,
    )


def price_batch(
    items: Sequence[BatchBondInput],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> list[BatchPricingResult]:
    """Validate and price a list of bonds via the vectorized NumPy fast path."""
    if not items:
        return []

    matrices = prepare_batch_matrices(items)
    arrays = price_batch_vectorized(matrices, chunk_size=chunk_size)

    return [
        BatchPricingResult(
            isin=item.term_sheet.isin,
            settlement_date=item.settlement_date,
            yield_to_maturity=float(item.yield_to_maturity),
            accrued_interest=float(arrays.accrued[idx]),
            clean_price=float(arrays.clean[idx]),
            dirty_price=float(arrays.dirty[idx]),
            accrued_per_100=float(arrays.accrued_per_100[idx]),
            clean_per_100=float(arrays.clean_per_100[idx]),
            dirty_per_100=float(arrays.dirty_per_100[idx]),
        )
        for idx, item in enumerate(items)
    ]


def build_synthetic_batch_matrices(
    n_bonds: int,
    max_periods: int = 20,
    seed: int = 42,
) -> BatchMatrices:
    """Deterministically build synthetic padded cash-flow matrices for stress benchmarking."""
    if n_bonds < 0 or max_periods < 1:
        raise ValueError("n_bonds must be >= 0 and max_periods >= 1")
    if n_bonds == 0:
        return prepare_batch_matrices([])

    rng = np.random.default_rng(seed)
    freqs = rng.choice(np.array([1.0, 2.0, 4.0], dtype=np.float64), size=n_bonds)
    coupons = rng.uniform(0.01, 0.12, size=n_bonds)
    yields = rng.uniform(-0.01, 0.15, size=n_bonds)
    face_values = np.full(n_bonds, 100.0, dtype=np.float64)
    w = rng.uniform(0.05, 1.0, size=n_bonds)
    periods = rng.integers(2, max_periods + 1, size=n_bonds)

    col_idx = np.arange(max_periods, dtype=np.float64)[None, :]
    mask = col_idx < periods[:, None]
    is_last = col_idx == (periods[:, None] - 1)

    periodic_cpn = (face_values * coupons / freqs)[:, None]
    cf_mat = np.where(mask, periodic_cpn, 0.0)
    cf_mat = np.where(is_last, cf_mat + face_values[:, None], cf_mat)
    exp_mat = np.where(mask, w[:, None] + col_idx, 0.0)
    accrued = (face_values * coupons / freqs) * (1.0 - w)

    return BatchMatrices(
        cash_flows=cf_mat,
        exponents=exp_mat,
        yields=yields,
        frequencies=freqs,
        accrued=accrued,
        face_values=face_values,
    )


def decimal_relative_error(ref_val: Decimal, batch_val: float) -> float:
    """Compute |ref - batch| / max(|ref|, 1.0) for parity checks against Decimal reference."""
    ref_f = float(ref_val)
    denom = max(abs(ref_f), 1.0)
    return abs(ref_f - batch_val) / denom
