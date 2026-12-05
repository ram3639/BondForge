"""Tests for price elasticity of demand module (Phase P7)."""

import math

import pytest
from pydantic import ValidationError

from bond_engine.elasticity import (
    arc_elasticity,
    estimate_elasticity,
    generate_synthetic_observations,
    link_yield_change_to_demand,
    student_t_critical_95,
)
from bond_engine.models import ElasticityObservation


class TestExactAndSyntheticEstimation:
    """OLS, CI, arc elasticity, revenue view, and synthetic seed determinism."""

    @pytest.mark.parametrize(
        ("true_e", "expected_cls", "expected_rev_dir"),
        [
            (-1.5, "elastic", "hurts"),
            (-0.5, "inelastic", "helps"),
            (-1.0, "unit_elastic", "neutral"),
            (0.4, "inelastic", "helps"),
        ],
    )
    def test_exact_power_law_recovery(
        self,
        true_e: float,
        expected_cls: str,
        expected_rev_dir: str,
    ) -> None:
        prices = [90.0, 95.0, 100.0, 105.0, 110.0]
        obs = [
            ElasticityObservation(price=p, quantity=1000.0 * ((p / 100.0) ** true_e))
            for p in prices
        ]
        report = estimate_elasticity(obs, target_price=100.0)
        assert report.n_observations == 5
        assert report.n_used == 5
        assert report.elasticity == pytest.approx(true_e, abs=1e-12)
        assert report.standard_error == pytest.approx(0.0, abs=1e-12)
        assert report.r_squared == pytest.approx(1.0, abs=1e-12)
        assert report.classification == expected_cls
        assert report.revenue_direction_on_price_increase == expected_rev_dir
        assert report.expected_quantity == pytest.approx(1000.0, rel=1e-12)
        assert report.expected_revenue == pytest.approx(100_000.0, rel=1e-12)

    def test_student_t_critical_values_match_closed_forms(self) -> None:
        # df=1 (Cauchy): tan(0.475 * pi)
        assert student_t_critical_95(1) == pytest.approx(math.tan(0.475 * math.pi), rel=1e-9)
        # df=2 closed form: sqrt(1.805 / 0.0975)
        assert student_t_critical_95(2) == pytest.approx(math.sqrt(1.805 / 0.0975), rel=1e-9)
        # Large df approaches normal z_{0.975}
        assert student_t_critical_95(1_000_000) == pytest.approx(1.95996398454, rel=1e-6)

    def test_synthetic_seeded_observations_deterministic_and_covers_ci(self) -> None:
        obs1 = generate_synthetic_observations(
            n=30,
            base_price=100.0,
            base_quantity=1000.0,
            true_elasticity=-1.8,
            noise_std=0.02,
            seed=42,
        )
        obs2 = generate_synthetic_observations(
            n=30,
            base_price=100.0,
            base_quantity=1000.0,
            true_elasticity=-1.8,
            noise_std=0.02,
            seed=42,
        )
        assert obs1 == obs2

        report = estimate_elasticity(obs1)
        assert report.ci_95_low <= -1.8 <= report.ci_95_high
        assert report.r_squared > 0.90
        assert report.classification == "elastic"

    def test_hand_computed_arc_elasticity(self) -> None:
        # (100, 1000) to (120, 800): (-200/900) / (20/110) = -11/9
        val = arc_elasticity(100.0, 1000.0, 120.0, 800.0)
        assert val == pytest.approx(-11.0 / 9.0, rel=1e-12)


class TestOutliersAndBondLinkage:
    """Outlier handling and bond duration yield-to-demand translation."""

    def test_outlier_detection_and_optional_exclusion(self) -> None:
        prices = [90.0, 94.0, 98.0, 100.0, 102.0, 106.0, 110.0, 114.0]
        obs = [
            ElasticityObservation(
                price=p,
                quantity=(50_000.0 if idx == 4 else 1000.0 * ((p / 100.0) ** -1.5)),
            )
            for idx, p in enumerate(prices)
        ]

        raw_report = estimate_elasticity(obs, exclude_outliers=False)
        assert raw_report.outlier_indices == [4]
        assert raw_report.n_used == 8

        clean_report = estimate_elasticity(obs, exclude_outliers=True)
        assert clean_report.outlier_indices == [4]
        assert clean_report.n_used == 7
        assert clean_report.elasticity == pytest.approx(-1.5, abs=1e-9)

    def test_yield_shock_to_bond_price_and_quantity_response(self) -> None:
        obs = [
            ElasticityObservation(price=p, quantity=1000.0 * ((p / 100.0) ** -1.6))
            for p in (95.0, 98.0, 100.0, 102.0, 105.0)
        ]
        # Yield up +50 bps (0.005), modified duration 5.0 -> price drops -2.5%
        report = estimate_elasticity(
            obs,
            target_price=100.0,
            modified_duration=5.0,
            delta_yield=0.005,
        )
        assert report.bond_response is not None
        assert report.bond_response.pct_price_change == pytest.approx(-0.025, rel=1e-12)
        assert report.bond_response.projected_price == pytest.approx(97.5, rel=1e-12)
        expected_q_pct = (0.975**-1.6) - 1.0
        assert report.bond_response.pct_quantity_change == pytest.approx(expected_q_pct, rel=1e-12)
        assert report.bond_response.projected_quantity == pytest.approx(
            1000.0 * (1.0 + expected_q_pct),
            rel=1e-12,
        )

    def test_link_yield_with_convexity(self) -> None:
        resp = link_yield_change_to_demand(
            elasticity=-1.2,
            modified_duration=6.0,
            delta_yield=0.01,
            base_price=100.0,
            base_quantity=500.0,
            convexity=40.0,
        )
        # -6*0.01 + 0.5*40*(0.01^2) = -0.06 + 0.002 = -0.058
        assert resp.pct_price_change == pytest.approx(-0.058, rel=1e-12)
        assert resp.projected_price == pytest.approx(94.2, rel=1e-12)


class TestElasticityEdgeCasesAndValidation:
    """Reject fewer than 3 points, non-positive values, zero variance, and bad inputs."""

    def test_fewer_than_three_points_rejected(self) -> None:
        obs2 = [
            ElasticityObservation(price=100.0, quantity=500.0),
            ElasticityObservation(price=105.0, quantity=450.0),
        ]
        with pytest.raises(ValueError, match="At least 3"):
            estimate_elasticity(obs2)

    def test_zero_or_negative_values_rejected(self) -> None:
        with pytest.raises(ValidationError, match="strictly positive"):
            ElasticityObservation(price=0.0, quantity=100.0)
        with pytest.raises(ValidationError, match="strictly positive"):
            ElasticityObservation(price=100.0, quantity=-5.0)
        with pytest.raises(ValidationError, match="Boolean"):
            ElasticityObservation(price=True, quantity=100.0)  # type: ignore[arg-type]

    def test_zero_price_variance_rejected(self) -> None:
        obs = [
            ElasticityObservation(price=100.0, quantity=500.0),
            ElasticityObservation(price=100.0, quantity=510.0),
            ElasticityObservation(price=100.0, quantity=490.0),
        ]
        with pytest.raises(ValueError, match="zero variance"):
            estimate_elasticity(obs)

    def test_constant_quantity_zero_elasticity_no_nan(self) -> None:
        obs = [
            ElasticityObservation(price=95.0, quantity=500.0),
            ElasticityObservation(price=100.0, quantity=500.0),
            ElasticityObservation(price=105.0, quantity=500.0),
        ]
        report = estimate_elasticity(obs)
        assert report.elasticity == pytest.approx(0.0, abs=1e-12)
        assert report.r_squared == pytest.approx(1.0, abs=1e-12)
        assert report.classification == "inelastic"
        assert report.revenue_direction_on_price_increase == "helps"

    def test_arc_and_shock_invalid_inputs_rejected(self) -> None:
        with pytest.raises(ValueError, match="zero price change"):
            arc_elasticity(100.0, 500.0, 100.0, 400.0)
        with pytest.raises(ValueError, match="non-positive bond price"):
            link_yield_change_to_demand(-1.5, modified_duration=10.0, delta_yield=0.20)
        obs = generate_synthetic_observations(n=5)
        with pytest.raises(ValueError, match="together"):
            estimate_elasticity(obs, modified_duration=4.0)
