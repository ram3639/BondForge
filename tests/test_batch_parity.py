"""Tests for NumPy batch pricing parity against Decimal reference path (Phase P6)."""

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bond_engine.batch import (
    BatchMatrices,
    decimal_relative_error,
    prepare_batch_matrices,
    price_batch,
    price_batch_vectorized,
)
from bond_engine.daycount import DayCountConvention
from bond_engine.models import AmortizationEntry, BatchBondInput, BondTermSheet
from bond_engine.pricing import price_bond_exact


def _make_mixed_batch() -> list[BatchBondInput]:
    """Construct a diverse batch covering all conventions, stubs, zero-coupon, and amortization."""
    conventions = list(DayCountConvention)
    freqs = [1, 2, 4, 12]
    items: list[BatchBondInput] = []

    for idx in range(24):
        dc = conventions[idx % len(conventions)]
        freq = freqs[idx % len(freqs)]
        coupon = (
            Decimal("0")
            if idx % 5 == 0
            else Decimal("0.04") + Decimal(idx % 6) * Decimal("0.01")
        )
        sheet = BondTermSheet(
            isin=f"TEST{idx:04d}",
            face_value=Decimal("100") if idx % 2 == 0 else Decimal("1000"),
            coupon_rate=coupon,
            coupon_frequency=freq,
            issue_date=date(2023, 1, 15),
            first_coupon_date=date(2023, 10, 15) if idx % 7 == 0 and freq in (1, 2) else None,
            maturity_date=date(2028, 1, 15),
            day_count=dc,
            end_of_month=(idx % 3 == 0),
        )
        y = (
            Decimal("-0.01")
            if idx % 4 == 0
            else Decimal("0.05") + Decimal(idx % 8) * Decimal("0.01")
        )
        settle = date(2024, 1 + (idx % 11), 15 if idx % 2 == 0 else 20)
        items.append(BatchBondInput(term_sheet=sheet, yield_to_maturity=y, settlement_date=settle))

    # Add an amortizing bond
    amort_sheet = BondTermSheet(
        isin="AMORT001",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.075"),
        coupon_frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        day_count="30/360 US",
        amortization=[
            AmortizationEntry(date=date(2024, 7, 15), principal_fraction=Decimal("0.25")),
            AmortizationEntry(date=date(2025, 1, 15), principal_fraction=Decimal("0.25")),
            AmortizationEntry(date=date(2025, 7, 15), principal_fraction=Decimal("0.25")),
            AmortizationEntry(date=date(2026, 1, 15), principal_fraction=Decimal("0.25")),
        ],
    )
    items.append(
        BatchBondInput(
            term_sheet=amort_sheet,
            yield_to_maturity=Decimal("0.06"),
            settlement_date=date(2024, 10, 15),
        )
    )
    return items


def test_i10_mixed_batch_matches_decimal_reference_within_1e_9() -> None:
    items = _make_mixed_batch()
    # Chunk size smaller than len(items) tests multi-chunk boundary
    batch_results = price_batch(items, chunk_size=7)
    assert len(batch_results) == len(items)

    for item, batch_res in zip(items, batch_results, strict=True):
        ref = price_bond_exact(item.term_sheet, item.yield_to_maturity, item.settlement_date)
        assert batch_res.isin == ref.isin
        assert decimal_relative_error(ref.dirty_price, batch_res.dirty_price) <= 1e-9
        assert decimal_relative_error(ref.clean_price, batch_res.clean_price) <= 1e-9
        assert decimal_relative_error(ref.accrued_interest, batch_res.accrued_interest) <= 1e-9
        assert decimal_relative_error(ref.dirty_per_100, batch_res.dirty_per_100) <= 1e-9
        assert decimal_relative_error(ref.clean_per_100, batch_res.clean_per_100) <= 1e-9


def test_empty_batch_returns_empty() -> None:
    assert price_batch([]) == []
    mats = prepare_batch_matrices([])
    arr_res = price_batch_vectorized(mats)
    assert len(arr_res.dirty) == 0
    assert len(arr_res.clean) == 0


def test_batch_determinism_i5() -> None:
    items = _make_mixed_batch()
    r1 = price_batch(items)
    r2 = price_batch(items)
    assert r1 == r2


def test_batch_rejects_invalid_inputs_i12() -> None:
    bad_mats = BatchMatrices(
        cash_flows=np.array([[103.0]], dtype=np.float64),
        exponents=np.array([[1.0]], dtype=np.float64),
        yields=np.array([-1.5], dtype=np.float64),
        frequencies=np.array([1.0], dtype=np.float64),
        accrued=np.array([0.0], dtype=np.float64),
        face_values=np.array([100.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="1 \\+ yield / frequency > 0"):
        price_batch_vectorized(bad_mats)

    with pytest.raises(ValueError, match="chunk_size"):
        price_batch_vectorized(bad_mats, chunk_size=0)
