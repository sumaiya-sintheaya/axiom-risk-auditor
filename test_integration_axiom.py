import unittest
import numpy as np
import pandas as pd

from scipy.stats import norm

from risk_metrics import calculate_risk

from multi_asset_engine import construct_portfolio, load_asset_returns

from garch_engine import fit_garch
from garch_simulation import simulate_garch

from garch_student_engine import fit_garch_student, simulate_garch_student


class TestPortfolioIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)

        cls.returns = pd.DataFrame(
            rng.normal(0.0005, 0.012, size=(1254, 4)),
            columns=["SPY", "QQQ", "GLD", "TLT"],
        )

        cls.portfolio = construct_portfolio(cls.returns, [0.25, 0.25, 0.25, 0.25])

    def test_normal_pipeline(self):
        rng = np.random.default_rng(42)

        samples = rng.normal(
            self.portfolio.mean(), self.portfolio.std(ddof=1), size=100000
        )

        risk = calculate_risk(10000, 10000 * (1 + samples), 99)

        expected_var = 10000 * (
            norm.ppf(0.99) * self.portfolio.std(ddof=1) - self.portfolio.mean()
        )

        self.assertAlmostEqual(risk["value_at_risk"], expected_var, delta=5)

    def test_garch_pipeline(self):
        fitted = fit_garch(self.portfolio)

        samples = simulate_garch(fitted, (2000, 21), seed=42)

        values = 10000 * np.prod(1 + samples, axis=1)

        risk = calculate_risk(10000, values, 99)

        self.assertTrue(np.isfinite(values).all())

        self.assertGreaterEqual(risk["expected_shortfall"], risk["value_at_risk"])

    def test_student_garch_pipeline(self):
        fitted = fit_garch_student(self.portfolio)

        samples = simulate_garch_student(fitted, (2000, 21), seed=42)

        values = 10000 * np.prod(1 + samples, axis=1)

        risk = calculate_risk(10000, values, 99)

        self.assertTrue(np.isfinite(values).all())

        self.assertGreaterEqual(risk["expected_shortfall"], risk["value_at_risk"])

    def test_full_allocation_to_one_asset(self):
        actual = construct_portfolio(self.returns, [1, 0, 0, 0])

        np.testing.assert_allclose(actual, self.returns["SPY"].to_numpy())

    def test_nonfinite_weights(self):
        with self.assertRaises(ValueError):
            construct_portfolio(self.returns, [np.nan, 0.5, 0.25, 0.25])

    def test_duplicate_tickers(self):
        with self.assertRaises(ValueError):
            load_asset_returns(["SPY", "SPY"])


class TestRiskEdgeCases(unittest.TestCase):
    def test_no_losses(self):
        values = np.full(100, 11000.0)

        risk = calculate_risk(10000, values, 99)

        self.assertEqual(risk["probability_of_loss"], 0)

    def test_all_losses(self):
        values = np.full(100, 9000.0)

        risk = calculate_risk(10000, values, 99)

        self.assertEqual(risk["probability_of_loss"], 100)

    def test_confidence_monotonicity(self):
        values = np.linspace(5000, 15000, 1000)

        risk95 = calculate_risk(10000, values, 95)

        risk99 = calculate_risk(10000, values, 99)

        self.assertGreaterEqual(risk99["value_at_risk"], risk95["value_at_risk"])

        self.assertGreaterEqual(
            risk99["expected_shortfall"], risk95["expected_shortfall"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
