 
import unittest

import numpy as np

from model_comparison import (
    calculate_risk,
    relative_difference,
    simulate_models,
    student_t_scale,
)


class TestModelComparison(unittest.TestCase):

    def test_reproducibility(self):
        a1, b1 = simulate_models(
            num_simulations=100, trading_days=10, seed=42
        )

        a2, b2 = simulate_models(
            num_simulations=100, trading_days=10, seed=42
        )

        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(b1, b2)

    def test_simulation_dimensions(self):
        normal, student = simulate_models(
            num_simulations=30, trading_days=5
        )

        self.assertEqual(normal.shape, (30, 5))
        self.assertEqual(student.shape, (30, 5))

    def test_student_t_volatility_scaling(self):
        scale = student_t_scale(0.01, 5)

        standard_deviation = scale * np.sqrt(5 / 3)

        self.assertAlmostEqual(standard_deviation, 0.01)

    def test_compounding(self):
        returns = np.array([[0.10, -0.10]])

        var, es = calculate_risk(returns, 2, 95)

        self.assertAlmostEqual(var, 100)
        self.assertAlmostEqual(es, 100)

    def test_small_sample_expected_shortfall(self):
        returns = np.array([
            [-0.10],
            [0.00],
            [0.10],
        ])

        var, es = calculate_risk(returns, 1, 99)

        self.assertAlmostEqual(var, 980)
        self.assertAlmostEqual(es, 1000)

    def test_fractional_tail(self):
        returns = np.array([
            [-0.10],
            [0.00],
            [0.10],
        ])

        var, es = calculate_risk(returns, 1, 50)

        self.assertAlmostEqual(var, 0)
        self.assertAlmostEqual(es, 1000 / 1.5)

    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):
            calculate_risk(np.zeros((5, 2)), 3, 95)

    def test_invalid_return(self):
        with self.assertRaises(ValueError):
            calculate_risk(np.array([[-1.01]]), 1, 95)

    def test_invalid_degrees_of_freedom(self):
        with self.assertRaises(ValueError):
            student_t_scale(0.01, 2)

    def test_relative_comparison(self):
        self.assertAlmostEqual(
            relative_difference(100, 125), 25
        )

        self.assertIsNone(relative_difference(0, 125))


if __name__ == "__main__":
    unittest.main()
