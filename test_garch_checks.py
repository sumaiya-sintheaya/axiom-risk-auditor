import unittest
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
import garch_engine as normal
import garch_student_engine as student
from garch_simulation import simulate_garch

fits = (normal.fit_garch, student.fit_garch_student)
sims = (simulate_garch, student.simulate_garch_student)


class TestGarchChecks(unittest.TestCase):

    def setUp(self):
        self.model = Mock()
        self.model.params = {
            "mu": 1.,
            "omega": 1.,
            "alpha[1]": .25,
            "beta[1]": .5,
            "nu": 4.
        }
        self.model.forecast.return_value.variance = pd.DataFrame([[4.]])

    def test_invalid_history(self):
        for fit in fits:
            for bad in (np.nan, np.inf, -np.inf):
                with self.assertRaisesRegex(ValueError, "Invalid historical"):
                    fit([.01, bad])

    def test_failed_fit(self):
        for fit in fits:
            with patch(fit.__module__ + ".arch_model") as build:
                build.return_value.fit.return_value.convergence_flag = 1
                with self.assertRaisesRegex(RuntimeError, "estimation failed"):
                    fit([.01, -.02])

    def test_invalid_degrees(self):
        for nu in (2, 1.5):
            self.model.params["nu"] = nu
            with self.assertRaisesRegex(ValueError, "degrees of freedom"):
                student.simulate_garch_student(self.model, (1, 1))

    @patch("numpy.random.default_rng")
    def test_two_day_variance(self, rng):
        for sim, method, scale in zip(
            sims,
            ("standard_normal", "standard_t"),
            (1., np.sqrt(2))
        ):
            draw = getattr(rng.return_value, method)
            draw.side_effect = [
                np.array([2., 0.]) * scale,
                np.ones(2) * scale
            ]

            expected = [
                [.05, (1 + np.sqrt(7)) / 100],
                [.01, (1 + np.sqrt(3)) / 100]
            ]

            np.testing.assert_allclose(
                sim(self.model, (2, 2)),
                expected
            )

    def test_nonfinite_output(self):
        self.model.params["mu"] = np.nan
        for sim in sims:
            with self.assertRaisesRegex(ValueError, "Invalid"):
                sim(self.model, (1, 1))

    def test_total_loss(self):
        self.model.params["mu"] = -100.
        self.model.forecast.return_value.variance = pd.DataFrame([[0.]])
        for sim in sims:
            with self.assertRaisesRegex(ValueError, "-100%"):
                sim(self.model, (1, 1))
