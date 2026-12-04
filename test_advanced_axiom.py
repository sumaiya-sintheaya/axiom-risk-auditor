import unittest
import numpy as np

from garch_engine import fit_garch
from garch_simulation import simulate_garch

from garch_student_engine import fit_garch_student, simulate_garch_student

from uncertainty_engine import estimate_tail_risk, run_uncertainty


class TestSimulationEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)

        cls.historical = rng.normal(0.0005, 0.012, size=1254)

        cls.normal = fit_garch(cls.historical)

        cls.student = fit_garch_student(cls.historical)

    def test_normal_garch_shape(self):
        samples = simulate_garch(self.normal, (1000, 21), seed=42)

        self.assertEqual(samples.shape, (1000, 21))

        self.assertTrue(np.isfinite(samples).all())

        self.assertTrue(np.all(samples > -1))

    def test_student_garch_shape(self):
        samples = simulate_garch_student(self.student, (1000, 21), seed=42)

        self.assertEqual(samples.shape, (1000, 21))

        self.assertTrue(np.isfinite(samples).all())

        self.assertTrue(np.all(samples > -1))

    def test_normal_reproducibility(self):
        first = simulate_garch(self.normal, (1000, 21), seed=42)

        second = simulate_garch(self.normal, (1000, 21), seed=42)

        np.testing.assert_array_equal(first, second)

    def test_student_reproducibility(self):
        first = simulate_garch_student(self.student, (1000, 21), seed=42)

        second = simulate_garch_student(self.student, (1000, 21), seed=42)

        np.testing.assert_array_equal(first, second)

    def test_different_random_seeds(self):
        first = simulate_garch_student(self.student, (1000, 21), seed=42)

        second = simulate_garch_student(self.student, (1000, 21), seed=43)

        self.assertFalse(np.array_equal(first, second))

    def test_student_degrees_of_freedom(self):
        self.assertGreater(self.student.params["nu"], 2)

    def test_positive_forecast_variance(self):
        for fitted in [self.normal, self.student]:
            forecast = fitted.forecast(horizon=1, reindex=False)

            variance = forecast.variance.iloc[-1, 0]

            self.assertTrue(np.isfinite(variance))

            self.assertGreater(variance, 0)


class TestUncertaintyEngine(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)

        self.historical = rng.normal(0.0005, 0.012, size=1254)

    def test_tail_risk_ordering(self):
        results = estimate_tail_risk(self.historical, 10000, 99)

        for var, es in results.values():
            self.assertGreaterEqual(es, var)

    def test_uncertainty_capital_scaling(self):
        original = estimate_tail_risk(self.historical, 10000, 99)

        doubled = estimate_tail_risk(self.historical, 20000, 99)

        for model in original:
            np.testing.assert_allclose(doubled[model], np.asarray(original[model]) * 2)

    def test_bootstrap_intervals(self):
        result = run_uncertainty(self.historical, repetitions=30, block_size=20)

        self.assertEqual(len(result), 12)

        self.assertTrue((result["Upper Bound ($)"] >= result["Lower Bound ($)"]).all())

        self.assertTrue((result["Bootstrap SD ($)"] >= 0).all())

    def test_invalid_block_size(self):
        with self.assertRaises(ValueError):
            run_uncertainty(self.historical, repetitions=30, block_size=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
