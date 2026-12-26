"""Test the public data boundary without live downloads or private snapshots."""
import unittest
import numpy as np
import pandas as pd

from public_data import (
    demo_returns, parse_authorized_returns, source_key, replay_windows,
    equal_weight_benchmark, rolling_benchmark, MAX_BACKTEST_ROWS, MAX_UPLOAD_BYTES,
)


class TestPublicData(unittest.TestCase):
    def setUp(self):
        self.returns = demo_returns()
        self.csv = self.returns.to_csv().encode()

    def test_seeded_data_is_reproducible_and_distinct_from_market_tickers(self):
        pd.testing.assert_frame_equal(self.returns, demo_returns())
        self.assertEqual(self.returns.shape, (756, 4))
        self.assertEqual(list(self.returns), ["DEMO_A", "DEMO_B", "DEMO_C", "DEMO_D"])
        self.assertTrue(np.isfinite(self.returns.to_numpy()).all())
        self.assertGreater(self.returns.min().min(), -1)
        self.assertGreater(self.returns.iloc[170:230].std().mean(), self.returns.iloc[:150].std().mean())

    def test_authorized_upload_roundtrip_and_source_key(self):
        data = parse_authorized_returns(self.csv)
        np.testing.assert_allclose(data.to_numpy(), self.returns.to_numpy(), atol=1e-13)
        self.assertEqual(data.index.tolist(), self.returns.index.tolist())
        self.assertEqual(source_key(self.csv), source_key(self.csv))
        self.assertNotEqual(source_key(), source_key(self.csv))
        self.assertNotEqual(source_key(self.csv), source_key(self.csv + b"\n"))

    def test_bad_csvs_rejected(self):
        first = self.csv.decode().splitlines()
        bad = [
            b"", b"x" * (MAX_UPLOAD_BYTES + 1), b"\xff",
            b"Date,A\n2020-01-01,0.02", b"Date,A,A\n2020-01-01,1,2",
            b"Date,A,<script>\n2020-01-01,1,2",
            self.returns.iloc[:349].to_csv().encode(),
            self.returns.iloc[::-1].to_csv().encode(),
            pd.concat([self.returns, self.returns.iloc[-1:]]).to_csv().encode(),
            self.returns.assign(DEMO_A=0).to_csv().encode(),
            self.returns.assign(DEMO_A=-1).to_csv().encode(),
            self.returns.assign(DEMO_A=float("inf")).to_csv().encode(),
            self.returns.assign(DEMO_A=float("nan")).to_csv().encode(),
            self.returns.assign(DEMO_A=11).to_csv().encode(),
            (first[0] + "\n" + "\n".join(line.replace(line[:10], "not-a-date", 1) for line in first[1:])).encode(),
            (first[0] + "\n" + "\n".join(line+",999" for line in first[1:])).encode(),
        ]
        for i, content in enumerate(bad):
            with self.subTest(case=i):
                with self.assertRaises(ValueError):
                    parse_authorized_returns(content)

    def test_benchmark_uses_two_assets_and_rolling_cost_is_bounded(self):
        expected = self.returns[["DEMO_A","DEMO_B"]].to_numpy() @ [0.5,0.5]
        np.testing.assert_allclose(equal_weight_benchmark(self.returns), expected)
        longer = pd.concat([self.returns, self.returns.set_axis(pd.bdate_range("2010-01-01", periods=len(self.returns)))])
        roll = rolling_benchmark(longer)
        self.assertEqual(len(roll), MAX_BACKTEST_ROWS)
        pd.testing.assert_series_equal(roll, equal_weight_benchmark(longer).tail(MAX_BACKTEST_ROWS))

    def test_replay_labels_are_not_false_historical_claims(self):
        windows = replay_windows(self.returns, True)
        self.assertEqual(len(windows), 3)
        self.assertTrue(all(label.startswith("Fictional stress") and left > 0 and right > left for label,left,right in windows))
        self.assertTrue(all(label.startswith("Uploaded sample window") for label,_,_ in replay_windows(self.returns, False)))
        real_dates = self.returns.set_axis(pd.bdate_range("2019-01-01", periods=len(self.returns)))
        self.assertEqual(replay_windows(real_dates, False)[0][0], "2020 COVID Crash")


if __name__ == "__main__":
    unittest.main()
