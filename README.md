# BondForge — Yubi High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-rate and amortizing bond pricing engine built with Python 3.12, Pydantic v2, FastAPI, and NumPy.

## One-Command Run & Verification

```bash
# Local (Linux/macOS with GNU Make)
pip install -r requirements.txt
make test
make run
make bench
make api

# Docker (clean reproducible Python 3.12 environment)
docker build -t bondforge:latest .
docker run --rm bondforge:latest
docker run --rm bondforge:latest make test
```

On Windows PowerShell without `make`:

```powershell
.venv\Scripts\python.exe -m ruff check src tests benchmarks
.venv\Scripts\python.exe -m pytest
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m bond_engine.demo
.venv\Scripts\python.exe benchmarks\bench_batch.py
```

## Architecture Flow

```text
  API (api.py) / CLI Demo (demo.py)
       │
       ├──► Reference Path (Decimal prec=34, ROUND_HALF_EVEN)
       │       ├── pricing.py       (accrued, clean, dirty, exact & 6-dp boundary)
       │       ├── yield_solver.py  (safeguarded Newton-Raphson + [-0.5, 5.0] bisection)
       │       ├── risk.py          (Macaulay, modified duration, convexity, DV01)
       │       └── curve.py         (linear/log-linear interp, flat extrap, Z-spread)
       │
       ├──► Fast Path (NumPy float64, chunked 100k padded matrices)
       │       └── batch.py         (vectorized pricing, <= 1e-9 relative parity)
       │
       ├──► Demand Analytics
       │       └── elasticity.py    (log-log OLS, Student-t 95% CI, arc, yield shock)
       │
       └──► Core Foundation (zero FastAPI imports)
               ├── models.py        (Pydantic v2 term-sheet & market-data validation)
               ├── schedule.py      (backward schedule, stubs, EOM, amortization)
               ├── calendar.py      (NONE, FOLLOWING, MODIFIED_FOLLOWING, PRECEDING)
               └── daycount.py      (30/360 US, 30E/360, ACT/360, ACT/365F, ISDA, ICMA)
```

## API Endpoints & Precision Policy

Start the server (`make api` or `uvicorn bond_engine.api:app --port 8000`) and open `/docs` for interactive OpenAPI documentation:

| Endpoint | Purpose | Output Precision |
|---|---|---|
| `GET /health` | Liveness check | JSON metadata |
| `POST /v1/schedule` | Cash-flow schedule | `Decimal` strings |
| `POST /v1/price` | Clean, dirty, accrued | `Decimal` strings (6 dp) |
| `POST /v1/yield` | Yield-to-maturity solver | `Decimal` strings |
| `POST /v1/risk` | Duration, convexity, DV01 | `Decimal` strings (6 dp) |
| `POST /v1/price/curve` | Curve pricing & optional Z-spread | `Decimal` strings |
| `POST /v1/price/batch` | Vectorized batch pricing | IEEE-754 `float` |
| `POST /v1/elasticity` | Log-log OLS elasticity & shock | IEEE-754 `float` |

## Market Conventions & Numerical Policy

- **Reference Path**: `decimal.Decimal` (`prec=34`, `ROUND_HALF_EVEN`) with public prices rounded to 6 decimal places only at the output boundary.
- **Accrual vs Payment Dates**: Coupon accruals and ex-coupon boundary checks use unadjusted dates; `payment_date` applies `business_day_convention` (`NONE`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`) and optional user holidays.
- **Batch Fast Path**: Vectorized NumPy `float64` over chunked (`100,000`-row) padded cash-flow matrices, verified against the Decimal reference path within `<= 1e-9` relative error.

See [SUBMISSION.md](SUBMISSION.md) for mathematical formulations, invariants, benchmarks, and the AI Audit Log.
