import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from multi_asset_engine import load_asset_returns, construct_portfolio


@patch("multi_asset_engine.yf.download")
class TestAssetData(unittest.TestCase):
    def setUp(self):
        self.prices = pd.DataFrame({
            "AAA": np.arange(100., 353.),
            "BBB": np.arange(600., 347., -1),
        }, index=pd.date_range("2024-01-01", periods=253))

    def test_order_and_weighted_returns(self, download):
        download.return_value = {"Close": self.prices.iloc[::-1]}
        r = load_asset_returns([" bbb ", "aaa"])
        self.assertEqual(download.call_args.args[0], ["BBB", "AAA"])
        self.assertEqual(list(r.columns), ["BBB", "AAA"])
        pd.testing.assert_index_equal(r.index, self.prices.index[1:])
        p = construct_portfolio(r, [0.75, 0.25])
        np.testing.assert_allclose(p[0], -0.75/600 + 0.25/100)

    def test_single_asset(self, download):
        download.return_value = {"Close": self.prices["AAA"]}
        r = load_asset_returns(["aaa"])
        self.assertEqual(r.shape, (252, 1))
        self.assertAlmostEqual(r["AAA"].iloc[-1], 1/351)

    def test_invalid_symbols_before_download(self, download):
        for symbols in ([], ["aaa", " AAA "]):
            with self.assertRaisesRegex(ValueError, "Invalid or duplicate"):
                load_asset_returns(symbols)
        download.assert_not_called()

    def test_missing_asset(self, download):
        download.return_value = {"Close": self.prices[["AAA"]]}
        with self.assertRaisesRegex(ValueError, "Missing asset data"):
            load_asset_returns(["AAA", "BBB"])

    def test_short_history(self, download):
        download.return_value = {"Close": self.prices.iloc[:-1]}
        with self.assertRaisesRegex(ValueError, "Insufficient historical data"):
            load_asset_returns(["AAA", "BBB"])

    def test_infinite_return(self, download):
        self.prices.iloc[0, 0] = 0
        download.return_value = {"Close": self.prices}
        with self.assertRaisesRegex(ValueError, "Invalid historical returns"):
            load_asset_returns(["AAA", "BBB"])

    def test_missing_price_is_not_forward_filled(self, download):
        self.prices.iloc[30, 0] = np.nan
        download.return_value = {"Close": self.prices}
        with self.assertRaisesRegex(ValueError, "Insufficient historical data"):
            load_asset_returns(["AAA", "BBB"])
