import unittest

from advanced_backtest import exact_coverage_diagnostics


class TestExactCoverage(unittest.TestCase):

    def test_expected_breaches(self):
        result = exact_coverage_diagnostics(
            [0, 1, 1, 0], 0.25
        )

        self.assertAlmostEqual(
            result["Expected Breaches"], 1
        )

    def test_zero_breaches(self):
        result = exact_coverage_diagnostics(
            [0] * 20, 0.01
        )

        self.assertAlmostEqual(
            result["Exact Coverage P-value"], 1
        )

        self.assertEqual(
            result["Coverage CI Lower (%)"], 0
        )

        self.assertAlmostEqual(
            result["Coverage CI Upper (%)"],
            (1 - 0.025 ** (1 / 20)) * 100,
        )

    def test_all_breaches(self):
        result = exact_coverage_diagnostics(
            [1] * 4, 0.5
        )

        self.assertAlmostEqual(
            result["Exact Coverage P-value"], 0.125
        )

        self.assertEqual(
            result["Coverage CI Upper (%)"], 100
        )

    def test_transition_counts(self):
        result = exact_coverage_diagnostics(
            [0, 1, 1, 0], 0.25
        )

        self.assertEqual(result["Transitions 00"], 0)
        self.assertEqual(result["Transitions 01"], 1)
        self.assertEqual(result["Transitions 10"], 1)
        self.assertEqual(result["Transitions 11"], 1)

    def test_unreliable_fit(self):
        result = exact_coverage_diagnostics(
            [0, 0, 1, 0],
            0.25,
            reliable=False,
        )

        self.assertEqual(
            result["Exact Coverage Verdict"],
            "UNRELIABLE FIT",
        )

    def test_invalid_hits(self):
        with self.assertRaises(ValueError):
            exact_coverage_diagnostics([0, 2], 0.01)

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            exact_coverage_diagnostics([0, 1], 0)


if __name__ == "__main__":
    unittest.main()
