import unittest
import numpy as np
import pandas as pd

from risk_metrics import calculate_risk
from multi_asset_engine import construct_portfolio
from advanced_backtest import kupiec_test, christoffersen_test


class TestRiskMetrics(unittest.TestCase):
    def test_constant_loss(self):
        values = np.full(100, 9000.0)
        risk = calculate_risk(10000, values, 95)

        self.assertAlmostEqual(risk["value_at_risk"], 1000)

        self.assertAlmostEqual(risk["expected_shortfall"], 1000)

    def test_probability_of_loss(self):
        values = np.array([8000, 9000, 10000, 11000])

        risk = calculate_risk(10000, values, 95)

        self.assertAlmostEqual(risk["probability_of_loss"], 50)

    def test_capital_scaling(self):
        values = np.linspace(7000, 13000, 1000)

        original = calculate_risk(10000, values, 99)

        scaled = calculate_risk(20000, values * 2, 99)

        for metric in ["value_at_risk", "expected_shortfall"]:
            self.assertAlmostEqual(scaled[metric], original[metric] * 2)

    def test_expected_shortfall_consistency(self):
        values = np.linspace(5000, 15000, 1000)

        risk = calculate_risk(10000, values, 99)

        self.assertGreaterEqual(risk["expected_shortfall"], risk["value_at_risk"])


class TestPortfolioEngine(unittest.TestCase):
    def setUp(self):
        self.returns = pd.DataFrame(
            {"SPY": [0.01, -0.02, 0.03, 0.01], "QQQ": [0.02, -0.01, 0.04, -0.02]}
        )

    def test_weighted_returns(self):
        actual = construct_portfolio(self.returns, [0.5, 0.5])

        expected = np.array([0.015, -0.015, 0.035, -0.005])

        np.testing.assert_allclose(actual, expected)

    def test_covariance_consistency(self):
        weights = np.array([0.5, 0.5])

        portfolio = construct_portfolio(self.returns, weights)

        covariance = self.returns.cov().to_numpy()

        expected = np.sqrt(weights @ covariance @ weights)

        self.assertAlmostEqual(portfolio.std(ddof=1), expected)

    def test_invalid_weight_total(self):
        with self.assertRaises(ValueError):
            construct_portfolio(self.returns, [0.4, 0.4])

    def test_negative_weights(self):
        with self.assertRaises(ValueError):
            construct_portfolio(self.returns, [-0.2, 1.2])

    def test_weight_count_mismatch(self):
        with self.assertRaises(ValueError):
            construct_portfolio(self.returns, [1.0])


class TestStatisticalValidation(unittest.TestCase):
    def test_correct_coverage(self):
        hits = np.array([1] * 5 + [0] * 95)

        p = kupiec_test(hits, 0.05)

        self.assertAlmostEqual(p, 1.0)

    def test_excessive_breaches(self):
        hits = np.array([1] * 30 + [0] * 70)

        p = kupiec_test(hits, 0.05)

        self.assertLess(p, 0.05)

    def test_clustered_breaches(self):
        hits = np.array([0] * 450 + [1] * 50 + [0] * 500)

        p_ind, p_cc = christoffersen_test(hits, 0.05)

        self.assertLess(p_ind, 0.05)
        self.assertLess(p_cc, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
