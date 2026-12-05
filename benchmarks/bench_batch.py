"""Benchmark script comparing Decimal reference pricing against vectorized NumPy batch pricing."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

_SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from bond_engine.batch import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    build_synthetic_batch_matrices,
    price_batch_vectorized,
)
from bond_engine.models import BondTermSheet  # noqa: E402
from bond_engine.pricing import price_bond_exact  # noqa: E402


def _make_benchmark_bonds(count: int) -> list[tuple[BondTermSheet, Decimal, date]]:
    """Create deterministic heterogeneous bonds for Decimal single-bond timing."""
    conventions = ["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA"]
    freqs = [1, 2, 4, 12]
    items: list[tuple[BondTermSheet, Decimal, date]] = []
    for idx in range(count):
        freq = freqs[idx % len(freqs)]
        dc = conventions[idx % len(conventions)]
        sheet = BondTermSheet(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05") + Decimal(idx % 7) * Decimal("0.005"),
            coupon_frequency=freq,
            issue_date=date(2022, 1, 15),
            maturity_date=date(2027, 1, 15),
            day_count=dc,
        )
        y = Decimal("0.04") + Decimal(idx % 9) * Decimal("0.005")
        settle = date(2024, 3, 1 + (idx % 25))
        items.append((sheet, y, settle))
    return items


def run_benchmark(n_batch: int = 1_000_000, n_single: int = 1_000, max_periods: int = 20) -> None:
    """Run single-bond Decimal and vectorized NumPy batch benchmarks and print report."""
    print("=" * 72)
    print("BondForge Benchmark Report")
    print("=" * 72)
    print("Environment:")
    print(f"  OS / Arch : {platform.platform()}")
    print(f"  CPU       : {platform.processor() or 'unknown'} ({os.cpu_count()} logical cores)")
    print(f"  Python    : {platform.python_version()}")
    print(f"  NumPy     : {np.__version__}")
    print("Data Assumptions:")
    print(f"  Decimal path : {n_single} heterogeneous 5Y bonds (mixed day-counts & frequencies)")
    print(
        f"  Batch path   : {n_batch:,} pre-built padded float64 bonds "
        f"(up to {max_periods} periods, seed=42, chunk_size={DEFAULT_CHUNK_SIZE:,})"
    )
    print("-" * 72)

    # 1. Single-bond Decimal path latency
    single_items = _make_benchmark_bonds(n_single)
    # Warmup
    for sheet, y, settle in single_items[:20]:
        price_bond_exact(sheet, y, settle)

    latencies_ms: list[float] = []
    t_dec_start = time.perf_counter()
    for sheet, y, settle in single_items:
        t0 = time.perf_counter()
        price_bond_exact(sheet, y, settle)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    t_dec_total = time.perf_counter() - t_dec_start

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    p50_ms, p95_ms, p99_ms = np.percentile(lat_arr, [50.0, 95.0, 99.0])
    dec_throughput = n_single / t_dec_total

    # 2. Vectorized NumPy batch path
    matrices = build_synthetic_batch_matrices(n_batch, max_periods=max_periods, seed=42)
    # Warmup small chunk
    small_matrices = build_synthetic_batch_matrices(min(1000, n_batch), max_periods=max_periods)
    price_batch_vectorized(small_matrices)

    t_batch_start = time.perf_counter()
    result = price_batch_vectorized(matrices, chunk_size=DEFAULT_CHUNK_SIZE)
    t_batch_total = time.perf_counter() - t_batch_start
    assert len(result.dirty) == n_batch

    batch_throughput = n_batch / t_batch_total
    speedup = batch_throughput / dec_throughput

    print("Results:")
    print(f"  Decimal single-bond latency : p50={p50_ms:.3f} ms, "
          f"p95={p95_ms:.3f} ms, p99={p99_ms:.3f} ms")
    print(f"  Decimal throughput          : {dec_throughput:,.0f} bonds/sec")
    print(f"  NumPy batch ({n_batch:,})     : {t_batch_total:.3f} s "
          f"({batch_throughput:,.0f} bonds/sec)")
    print(f"  Decimal vs NumPy speedup    : {speedup:,.1f}x")
    print("=" * 72)


def main() -> None:
    """CLI entry point for batch benchmark."""
    parser = argparse.ArgumentParser(description="BondForge batch pricing benchmark")
    parser.add_argument("--n", type=int, default=1_000_000, help="Number of bonds in batch")
    parser.add_argument("--single", type=int, default=1_000, help="Number of Decimal single runs")
    parser.add_argument("--periods", type=int, default=20, help="Max periods per bond in batch")
    args = parser.parse_args()
    run_benchmark(n_batch=args.n, n_single=args.single, max_periods=args.periods)


if __name__ == "__main__":
    main()
