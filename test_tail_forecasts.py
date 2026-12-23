import unittest
import numpy as np

from scipy.integrate import quad
from scipy.stats import t

from tail_forecasts import (
    normal_expected_shortfall,
    student_t_expected_shortfall,
    historical_expected_shortfall,
)


class TestTailForecasts(unittest.TestCase):

    def test_normal_expected_shortfall(self):
        result = normal_expected_shortfall(
            0, 0.01, 95
        )

        self.assertAlmostEqual(
            result, 0.0206271281, places=8
        )

    def test_student_t_numerical_integration(self):
        mu = 0.0003
        sigma = 0.01
        df = 5

        scale = sigma * np.sqrt((df - 2) / df)

        distribution = t(
            df, loc=-mu, scale=scale
        )

        for confidence in [95, 99]:
            alpha = (100 - confidence) / 100

            threshold = distribution.ppf(
                confidence / 100
            )

            integral, _ = quad(
                lambda x: x * distribution.pdf(x),
                threshold,
                np.inf,
            )

            expected = integral / alpha

            actual = student_t_expected_shortfall(
                mu, sigma, df, confidence
            )

            self.assertAlmostEqual(
                actual, expected, places=8
            )

    def test_historical_fractional_tail(self):
        result = historical_expected_shortfall(
            [-0.08, -0.02, 0.01, 0.03],
            62.5
        )

        self.assertAlmostEqual(result, 0.06)

    def test_zero_volatility(self):
        self.assertAlmostEqual(
            normal_expected_shortfall(0.01, 0),
            -0.01
        )

        self.assertAlmostEqual(
            student_t_expected_shortfall(0.01, 0),
            -0.01
        )

    def test_confidence_sensitivity(self):
        self.assertGreater(
            normal_expected_shortfall(0, 0.01, 99),
            normal_expected_shortfall(0, 0.01, 95)
        )

    def test_invalid_volatility(self):
        with self.assertRaises(ValueError):
            normal_expected_shortfall(0, -0.01)

    def test_invalid_confidence(self):
        with self.assertRaises(ValueError):
            normal_expected_shortfall(0, 0.01, 100)

    def test_invalid_degrees_of_freedom(self):
        with self.assertRaises(ValueError):
            student_t_expected_shortfall(0, 0.01, 2)

    def test_nonfinite_input(self):
        with self.assertRaises(ValueError):
            normal_expected_shortfall(np.nan, 0.01)


if __name__ == "__main__":
    unittest.main()
