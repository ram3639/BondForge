# BondForge — Technical Submission

- **Problem Number & Title**: 1. High-Precision Bond Pricing Engine
- **Candidate Name**: Tirlangi Ram Mohan Rao
- **Institution & Roll Identifier**: VIT-AP University | 23BCE9944
- **GitHub Repository Link**: https://github.com/ram3639/BondForge
- **Target Commit Hash**: `e82076b49c9a131df1f142927354681abb1a62ec` (code freeze; this commit adds SHA to docs)

## 1. Problem Definition
Build a deterministic, high-throughput bond pricing engine taking a bond term sheet and market data to output cash-flow schedules, accrued interest, clean/dirty prices, yields, risk metrics, zero-curve valuations/Z-spreads, vectorized batch prices, and price elasticity of demand under standard market conventions.

## 2. Solution Approach with Use Case
A user submits a Pydantic v2 `BondTermSheet` (`face_value`, `coupon_rate`, `coupon_frequency`, dates, `day_count`, `business_day_convention`, `end_of_month`, `holidays`, `amortization`). `schedule.py` generates unadjusted accrual periods backward from maturity and business-day-adjusted payment dates. Reference modules (`pricing`, `yield_solver`, `risk`, `curve`) compute exact analytics; `batch.py` prices large books via NumPy; `elasticity.py` links demand response to duration.

**Trade-offs**:
- **Decimal vs float64**: Reference pricing uses `decimal.Decimal` (`prec=34`, `ROUND_HALF_EVEN`, 6-dp output boundary) for determinism; batch pricing uses padded NumPy `float64` matrices within `1e-9` relative parity.
- **Unadjusted accrual vs adjusted payment**: Accrual and ex-coupon checks use unadjusted dates while `payment_date` applies calendar rules.

## 3. User Interface Design
FastAPI REST service with OpenAPI docs at `/docs` returning `Decimal` strings on reference endpoints and IEEE-754 floats on `/v1/price/batch`, paired with a CLI demo (`make run` / `docker run`).

## 4. System Architecture & Technical Approach
- **Formulas**: Dirty price $\sum_{k=0}^{N-1} CF_k / (1 + y/f)^{w+k}$ (zero-coupon: `redemption / (1 + y/f)^(f*t)`), clean = dirty - accrued. Risk: $D_{mac} = \sum t_k PV_k / P$, $D_{mod} = D_{mac}/(1 + y/f)$, $DV01 = D_{mod} \cdot P \cdot 10^{-4}$, $C = \frac{1}{P}\sum PV_k t_k(t_k + 1/f)/(1 + y/f)^2$. Curve: $DF(t) = \exp(-(z(t) + s)t)$ default (plus periodic option), linear zero-rate or log-linear DF interpolation, flat extrapolation.
- **Algorithms & Layering**: Yield and Z-spread use safeguarded Newton-Raphson with analytic derivatives and `[-0.5, 5.0]` bisection fallback (`1e-12` tolerance, max 100 iterations). Batch pricing evaluates `exp(-exp * log(1 + y/f))` and `einsum` in `100k` chunks. Elasticity fits `ln Q = a + E ln P` via OLS (`n >= 3`, positive inputs, non-zero price variance), exact Student-`t` 95% CIs, midpoint arc elasticity, MAD outlier flagging, and duration shock linkage. Core modules never import FastAPI.

## 5. Invariants, Concurrency & Edge Conditions
| ID | Invariant / Edge Case | Verification |
|---|---|---|
| `I1` | Par bond clean = face on coupon dates | All 6 day-counts & 4 frequencies |
| `I2`–`I3` | Yield monotonicity & `1e-10` round-trip | Safeguarded Newton + Hypothesis |
| `I4` | Zero-coupon closed form; negative/high yields | `-3.5%` to `+150%` & zero yield |
| `I5`–`I8` | Determinism, totals, `dirty=clean+accrued`, ex-coupon | Byte-identical JSON & Hypothesis |
| `I9` | Positive convexity & DV01 bump-and-reprice | Finite diff (`<= 1e-8`) |
| `I10` | Batch parity `<= 1e-9` relative & empty batch | Mixed conventions (`~1e-15`) |
| `I11`–`I12` | Flat curve = yield pricing; invalid input -> 422 | Curve tests & 422 suite |
| Edge | Feb 29 EOM, 30/360 US 31st/Feb, stubs, amortizing, 1d/100y | Unit tests + elasticity edge cases |

## 6. Empirical Benchmarks & Performance Metrics
Measured via `benchmarks/bench_batch.py` (Windows 11, Intel64 20 logical cores, Python 3.12.10, NumPy 2.2.3):

| Workload | Measured | Target |
|---|---|---|
| Decimal single-bond (1,000 mixed 5Y bonds) | p50 `0.508 ms`, p95 `1.889 ms`, p99 `1.924 ms` (`1,239/s`) | `< 1 ms` median |
| NumPy batch (`1,000,000` bonds, 20 periods, `100k` chunks) | `0.287 s` (`3,486,985 bonds/sec`) | `>= 100k/s`, `< 30 s` |
| Decimal vs NumPy speedup | `2,815.1x` | — |
| `POST /v1/price` API latency | p95 `< 20 ms` (`test_api.py`) | `< 20 ms` |

## 7. Trade-Off Analysis & Scalability Limits
Padded `(N, M)` float64 matrices trade memory on heterogeneous maturities for SIMD throughput; `100k` chunking caps intermediate buffers (~16 MB). Python's GIL limits single-process schedule builds, mitigated via multi-worker Uvicorn. At 10x scale, compile schedule generation in Rust/PyO3 and cache schedules by canonical term-sheet hash.

## 8. AI Assistance Audit Log
- **Tools**: Antigravity IDE with `Gemini 4 Hydrogen High`.
- **Real bugs caught**:
  1. `daycount.py` (`ACT/ACT ICMA`) reused one index (`idx = -1`) for backward/forward stepping, which would repeat `ref_end` as a zero-length interval when `end > ref_end`; fixed with `end_idx = 0`.
  2. Pydantic v2 coerced `True` to `1` before `"after"` validators ran, letting `coupon_frequency=True` pass `{1, 2, 4, 12}`; fixed with `mode="before"` boolean rejection.
  3. Hypothesis caught that a Feb 29 issue ending Feb 28 with `end_of_month=False` creates a 1-day front stub, and external `Decimal` checks need `localcontext(prec=34)`.
