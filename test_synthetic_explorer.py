"""Offline verification of public-demo payload against existing AXIOM code."""
import json
from pathlib import Path
import unittest
import numpy as np

from examples.synthetic_explorer import (
    ROOT, SEED, CAPITAL, N_PATHS, N_DAYS, WEIGHTS, HORIZONS, CONFIDENCES,
    MODELS, synthetic_assets, portfolio, path_statistics, results,
)
from backtest import run_basic_backtest
from model_comparison import simulate_models
from risk_metrics import calculate_risk


class TestSyntheticExplorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = results()

    def test_synthetic_fixture(self):
        a = synthetic_assets()
        self.assertEqual(a.shape, (N_DAYS, 2))
        np.testing.assert_array_equal(a, synthetic_assets())
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue((a > -1).all())

    def test_portfolio_weights(self):
        a = synthetic_assets()
        np.testing.assert_allclose(portfolio(100), a[:, 0])
        np.testing.assert_allclose(portfolio(0), a[:, 1])
        np.testing.assert_allclose(portfolio(50), a.mean(axis=1))
        with self.assertRaises(ValueError):
            portfolio(37)

    def test_drawdown_known_values(self):
        d = path_statistics(np.array([.1, -.2, .25, .01]))
        np.testing.assert_allclose(d["drawdown"], [0, 0, -20, 0, 0], atol=1e-12)
        self.assertAlmostEqual(d["max_drawdown"], -20)
        self.assertEqual(d["underwater_days"], 1)

    def test_all_scenario_grid_and_histogram_counts(self):
        self.assertEqual(set(self.data["scenarios"]), set(map(str, WEIGHTS)))
        for sc in self.data["scenarios"].values():
            self.assertEqual(len(sc["drawdown"]), N_DAYS + 1)
            self.assertEqual(set(sc["horizons"]), set(map(str, HORIZONS)))
            for h in sc["horizons"].values():
                self.assertEqual(len(h["bins"]), 41)
                self.assertEqual(set(h["models"]), set(MODELS))
                for m in h["models"].values():
                    self.assertEqual(sum(m["histogram"]), N_PATHS)
                    self.assertEqual(set(m["metrics"]), set(map(str, CONFIDENCES)))
                    for r in m["metrics"].values():
                        self.assertTrue(np.isfinite(list(r.values())).all())
                        self.assertTrue(0 <= r["probability_of_loss"] <= 100)

    def test_default_source_simulation(self):
        hist = portfolio(50)
        normal, student = simulate_models(daily_return=hist.mean(), daily_volatility=hist.std(ddof=1),
            trading_days=max(HORIZONS), num_simulations=N_PATHS, seed=SEED + 50)
        for name, arr in [("Gaussian", normal), ("Student-t (df=5)", student)]:
            m = calculate_risk(CAPITAL, CAPITAL * np.prod(1 + arr[:, :21], axis=1), 95)
            actual = self.data["scenarios"]["50"]["horizons"]["21"]["models"][name]["metrics"]["95"]
            for key, value in m.items():
                self.assertAlmostEqual(actual[key], float(value), places=9)

    def test_backtest_matches_source(self):
        expected = run_basic_backtest(portfolio(50), window=252, initial_value=CAPITAL).to_dict("records")
        self.assertEqual(self.data["scenarios"]["50"]["backtest"], expected)
        self.assertTrue(all(row["Observations"] == 348 for row in expected))

    def test_generated_artifact_matches_payload(self):
        stored = json.loads((ROOT / "public-demo/scenarios.json").read_text())
        # Numerical tolerance across compatible NumPy/pandas environments.
        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    if key != "environment":
                        compare(a[key], b[key])
            elif isinstance(a, list):
                self.assertEqual(len(a), len(b))
                for aa, bb in zip(a, b):
                    compare(aa, bb)
            elif isinstance(a, (int, float)):
                self.assertAlmostEqual(a, b, delta=max(1e-7, abs(a)*1e-10))
            else:
                self.assertEqual(a, b)
        compare(stored, self.data)
        html = (ROOT / "public-demo/index.html").read_text()
        embedded = html.split('<script id="scenario-data" type="application/json">', 1)[1].split("</script>",1)[0]
        self.assertEqual(json.loads(embedded), stored)
        self.assertNotIn("__AXIOM_DATA__", html)
        self.assertNotIn("__AXIOM_ARTWORK__", html)


if __name__ == "__main__":
    unittest.main()
