"""CLI demo entry point for `make run` (FR-11)."""

from __future__ import annotations

import json
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

from bond_engine.batch import (
    build_synthetic_batch_matrices,
    decimal_relative_error,
    price_batch,
    price_batch_vectorized,
)
from bond_engine.curve import price_bond_curve, solve_z_spread
from bond_engine.elasticity import estimate_elasticity, generate_synthetic_observations
from bond_engine.models import BatchBondInput, BondTermSheet, CurvePoint, ZeroCurve
from bond_engine.pricing import price_bond, price_bond_exact
from bond_engine.risk import compute_risk
from bond_engine.schedule import generate_schedule
from bond_engine.yield_solver import solve_yield

_DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "sample_bonds.json"


def run_demo(sample_path: Path = _DEFAULT_SAMPLE_PATH, batch_n: int = 100_000) -> int:
    """Execute end-to-end BondForge demonstration and return exit code 0 on success."""
    t_start = time.perf_counter()
    raw_items = json.loads(sample_path.read_text(encoding="utf-8"))

    print("=" * 98)
    print("BondForge — Yubi High-Precision Bond Pricing Engine Demo")
    print("=" * 98)
    print(
        f"{'ISIN':<18} {'Rows':>4} {'Clean':>11} {'Dirty':>11} "
        f"{'Accrued':>9} {'YTM Err':>10} {'ModDur':>8} {'Conv':>8} {'DV01':>9}"
    )
    print("-" * 98)

    batch_inputs: list[BatchBondInput] = []
    first_mod_dur = 0.0

    for idx, entry in enumerate(raw_items):
        sheet = BondTermSheet.model_validate(entry["term_sheet"])
        y = Decimal(str(entry["yield_to_maturity"]))
        settle = date.fromisoformat(entry["settlement_date"])

        sched = generate_schedule(sheet)
        priced = price_bond(sheet, y, settle)
        exact = price_bond_exact(sheet, y, settle)
        solved = solve_yield(sheet, exact.clean_price, settle, price_type="clean")
        if not solved.converged:
            raise RuntimeError(f"Yield solver failed to converge for {sheet.isin}")

        ytm_err = abs(solved.yield_to_maturity - y)
        if ytm_err > Decimal("1e-10"):
            raise RuntimeError(f"Round-trip YTM error {ytm_err} exceeded 1e-10 for {sheet.isin}")

        risk = compute_risk(sheet, y, settle)
        if idx == 0:
            first_mod_dur = float(risk.modified_duration)

        batch_inputs.append(
            BatchBondInput(term_sheet=sheet, yield_to_maturity=y, settlement_date=settle)
        )

        print(
            f"{(sheet.isin or entry['name']):<18} {len(sched.rows):>4} "
            f"{str(priced.clean_price):>11} {str(priced.dirty_price):>11} "
            f"{str(priced.accrued_interest):>9} {float(ytm_err):>10.2e} "
            f"{str(risk.modified_duration):>8} {str(risk.convexity):>8} {str(risk.dv01):>9}"
        )

    # Curve + Z-spread demo on first sample bond
    sample_sheet = batch_inputs[0].term_sheet
    sample_settle = batch_inputs[0].settlement_date
    sample_curve = ZeroCurve(
        points=[
            CurvePoint(tenor=Decimal("0.5"), zero_rate=Decimal("0.045")),
            CurvePoint(tenor=Decimal("2.0"), zero_rate=Decimal("0.055")),
            CurvePoint(tenor=Decimal("5.0"), zero_rate=Decimal("0.065")),
        ],
        interpolation="linear",
        compounding="continuous",
    )
    curve_priced = price_bond_curve(
        sample_sheet, sample_curve, sample_settle, z_spread=Decimal("0.01")
    )
    z_solved = solve_z_spread(
        sample_sheet, sample_curve, curve_priced.clean_price, sample_settle, price_type="clean"
    )
    print("-" * 98)
    print(
        f"Curve Demo ({sample_sheet.isin}): clean={curve_priced.clean_price}, "
        f"solved_z_spread={z_solved.z_spread:.6f} (converged={z_solved.converged}, "
        f"iters={z_solved.iterations})"
    )

    # Batch parity & small throughput demo
    batch_res = price_batch(batch_inputs)
    max_rel_err = max(
        decimal_relative_error(
            price_bond_exact(
                inp.term_sheet,
                inp.yield_to_maturity,
                inp.settlement_date,
            ).dirty_price,
            res.dirty_price,
        )
        for inp, res in zip(batch_inputs, batch_res, strict=True)
    )
    mats = build_synthetic_batch_matrices(batch_n, max_periods=20, seed=42)
    t_b0 = time.perf_counter()
    price_batch_vectorized(mats)
    t_batch = time.perf_counter() - t_b0
    print(
        f"Batch Demo: {len(batch_inputs)} sample parity max_rel_err={max_rel_err:.2e} | "
        f"{batch_n:,} vectorized bonds in {t_batch:.3f} s ({batch_n / t_batch:,.0f} bonds/sec)"
    )

    # Elasticity demo linked to first bond's modified duration
    obs = generate_synthetic_observations(n=25, true_elasticity=-1.5, noise_std=0.02, seed=42)
    el = estimate_elasticity(
        obs,
        target_price=100.0,
        modified_duration=first_mod_dur,
        delta_yield=0.005,
    )
    if el.bond_response is None:
        raise RuntimeError("Expected bond_response from duration-linked elasticity demo")
    print(
        f"Elasticity Demo: E={el.elasticity:.3f} (SE={el.standard_error:.3f}, "
        f"95% CI=[{el.ci_95_low:.3f}, {el.ci_95_high:.3f}], R2={el.r_squared:.3f}, "
        f"class={el.classification}) | +50bps yield shock -> "
        f"dP={el.bond_response.pct_price_change:.2%}, "
        f"dQ={el.bond_response.pct_quantity_change:.2%}"
    )

    elapsed = time.perf_counter() - t_start
    print("=" * 98)
    print(f"Completed all checks in {elapsed:.3f} s")
    return 0


def main() -> None:
    """CLI entry point."""
    sys.exit(run_demo())


if __name__ == "__main__":
    main()
