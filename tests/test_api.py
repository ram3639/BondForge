"""Tests for FastAPI endpoints, Decimal serialization, determinism, and 422 errors (Phase P8)."""

import time
from decimal import Decimal

import numpy as np
from fastapi.testclient import TestClient

from bond_engine.api import app

client = TestClient(app)

_SAMPLE_SHEET = {
    "isin": "US0000000001",
    "face_value": "100",
    "coupon_rate": "0.10",
    "coupon_frequency": 1,
    "issue_date": "2024-01-15",
    "maturity_date": "2027-01-15",
    "day_count": "ACT/ACT ICMA",
    "business_day_convention": "NONE",
    "end_of_month": False,
}


def test_health_and_openapi_docs() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    docs = client.get("/docs")
    assert docs.status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    for expected_path in (
        "/health",
        "/v1/schedule",
        "/v1/price",
        "/v1/yield",
        "/v1/risk",
        "/v1/price/curve",
        "/v1/price/batch",
        "/v1/elasticity",
    ):
        assert expected_path in paths


def test_schedule_endpoint_returns_decimal_strings() -> None:
    resp = client.post("/v1/schedule", json=_SAMPLE_SHEET)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["rows"]) == 3
    assert isinstance(data["total_principal"], str)
    assert data["total_principal"] == "100"
    assert isinstance(data["rows"][0]["coupon_amount"], str)
    assert Decimal(data["rows"][0]["coupon_amount"]) == Decimal("10")


def test_price_endpoint_textbook_vector_and_byte_determinism() -> None:
    payload = {
        "term_sheet": _SAMPLE_SHEET,
        "yield_to_maturity": "0.08",
        "settlement_date": "2024-01-15",
    }
    r1 = client.post("/v1/price", json=payload)
    r2 = client.post("/v1/price", json=payload)
    assert r1.status_code == 200
    assert r1.content == r2.content  # Byte-identical JSON output

    body = r1.json()
    assert isinstance(body["clean_price"], str)
    assert isinstance(body["dirty_price"], str)
    assert isinstance(body["accrued_interest"], str)
    assert body["clean_price"] == "105.154194"
    assert body["dirty_price"] == "105.154194"
    assert body["accrued_interest"] == "0.000000"


def test_yield_and_risk_endpoints() -> None:
    yield_resp = client.post(
        "/v1/yield",
        json={
            "term_sheet": _SAMPLE_SHEET,
            "price": "105.1541939744957229591982294462544",
            "settlement_date": "2024-01-15",
            "price_type": "clean",
        },
    )
    assert yield_resp.status_code == 200
    y_data = yield_resp.json()
    assert y_data["converged"] is True
    assert isinstance(y_data["yield_to_maturity"], str)
    assert abs(float(y_data["yield_to_maturity"]) - 0.08) < 1e-10

    risk_resp = client.post(
        "/v1/risk",
        json={
            "term_sheet": _SAMPLE_SHEET,
            "yield_to_maturity": "0.08",
            "settlement_date": "2024-01-15",
        },
    )
    assert risk_resp.status_code == 200
    r_data = risk_resp.json()
    for field in ("macaulay_duration", "modified_duration", "convexity", "dv01"):
        assert isinstance(r_data[field], str)
    assert float(r_data["convexity"]) > 0.0


def test_curve_endpoint_price_and_z_spread() -> None:
    curve = {
        "points": [
            {"tenor": "1", "zero_rate": "0.04"},
            {"tenor": "3", "zero_rate": "0.06"},
        ],
        "interpolation": "linear",
        "compounding": "continuous",
    }
    resp = client.post(
        "/v1/price/curve",
        json={
            "term_sheet": _SAMPLE_SHEET,
            "curve": curve,
            "settlement_date": "2024-01-15",
            "z_spread": "0.01",
        },
    )
    assert resp.status_code == 200
    priced = resp.json()
    assert isinstance(priced["clean_price"], str)
    assert priced["z_spread_iterations"] is None

    # Solve Z-spread back from clean price
    solve_resp = client.post(
        "/v1/price/curve",
        json={
            "term_sheet": _SAMPLE_SHEET,
            "curve": curve,
            "settlement_date": "2024-01-15",
            "target_price": priced["clean_price"],
            "price_type": "clean",
        },
    )
    assert solve_resp.status_code == 200
    solved = solve_resp.json()
    assert solved["z_spread_converged"] is True
    assert abs(float(solved["z_spread"]) - 0.01) < 1e-6


def test_batch_endpoint_returns_floats_and_handles_empty() -> None:
    empty_resp = client.post("/v1/price/batch", json={"items": []})
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"count": 0, "results": []}

    resp = client.post(
        "/v1/price/batch",
        json={
            "items": [
                {
                    "term_sheet": _SAMPLE_SHEET,
                    "yield_to_maturity": "0.08",
                    "settlement_date": "2024-01-15",
                }
            ]
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert isinstance(body["results"][0]["clean_price"], float)
    assert abs(body["results"][0]["clean_price"] - 105.15419397449573) < 1e-9


def test_elasticity_endpoint_observations_and_synthetic() -> None:
    resp = client.post(
        "/v1/elasticity",
        json={
            "synthetic_seed": 42,
            "synthetic_n": 20,
            "target_price": 100.0,
            "modified_duration": 2.5,
            "delta_yield": 0.005,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["classification"] == "elastic"
    assert body["bond_response"] is not None

    bad_resp = client.post(
        "/v1/elasticity",
        json={
            "observations": [
                {"price": 100.0, "quantity": 500.0},
                {"price": 105.0, "quantity": 450.0},
            ]
        },
    )
    assert bad_resp.status_code == 422


def test_invalid_inputs_return_422_i12() -> None:
    # Maturity <= issue
    r1 = client.post(
        "/v1/schedule",
        json={**_SAMPLE_SHEET, "maturity_date": "2024-01-15"},
    )
    assert r1.status_code == 422

    # Settlement on maturity
    r2 = client.post(
        "/v1/price",
        json={
            "term_sheet": _SAMPLE_SHEET,
            "yield_to_maturity": "0.08",
            "settlement_date": "2027-01-15",
        },
    )
    assert r2.status_code == 422

    # Invalid yield (1 + y/f <= 0)
    r3 = client.post(
        "/v1/price",
        json={
            "term_sheet": _SAMPLE_SHEET,
            "yield_to_maturity": "-1.0",
            "settlement_date": "2024-01-15",
        },
    )
    assert r3.status_code == 422

    # Datetime string rejected
    r4 = client.post(
        "/v1/schedule",
        json={**_SAMPLE_SHEET, "issue_date": "2024-01-15T00:00:00"},
    )
    assert r4.status_code == 422

    # Excessive maturity horizon (>200y) rejected
    r5 = client.post(
        "/v1/schedule",
        json={**_SAMPLE_SHEET, "issue_date": "1900-01-15", "maturity_date": "2500-01-15"},
    )
    assert r5.status_code == 422

    # Extreme overflow yield returns clean 422, not 500
    r6 = client.post(
        "/v1/price",
        json={
            "term_sheet": _SAMPLE_SHEET,
            "yield_to_maturity": "1e500000000",
            "settlement_date": "2024-01-15",
        },
    )
    assert r6.status_code == 422

    # Boolean/NaN elasticity fields rejected cleanly with 422
    r7 = client.post(
        "/v1/elasticity",
        json={"synthetic_seed": 42, "target_price": True},
    )
    assert r7.status_code == 422


def test_post_price_local_p95_latency_under_20ms() -> None:
    payload = {
        "term_sheet": _SAMPLE_SHEET,
        "yield_to_maturity": "0.08",
        "settlement_date": "2024-01-15",
    }
    # Warmup
    for _ in range(5):
        assert client.post("/v1/price", json=payload).status_code == 200

    latencies_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        resp = client.post("/v1/price", json=payload)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert resp.status_code == 200

    p95 = float(np.percentile(latencies_ms, 95.0))
    assert p95 < 20.0, f"POST /v1/price p95={p95:.2f} ms exceeded 20 ms"
