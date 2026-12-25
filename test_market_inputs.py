import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from multi_asset_engine import construct_portfolio


class TestMarketData(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.snapshot = (
            self.root / "data_private" /
            "benchmark-20261204-153125"
        )
        mock = patch("yfinance.download")
        self.download = mock.start()
        self.addCleanup(mock.stop)

    def load(self, live="0"):
        import runpy

        source = Path(__file__).resolve().with_name("market_data.py")
        original_resolve = Path.resolve
        temporary_source = self.root / source.name

        def resolve_path(path, *args, **kwargs):
            if path == source:
                return temporary_source
            return original_resolve(path, *args, **kwargs)

        with patch.dict("os.environ", AXIOM_ALLOW_LIVE_DATA=live):
            with patch.object(Path, "resolve", resolve_path):
                env = runpy.run_path(str(source))

        return env["returns"]

    def prepare(self, count=1, spy="0.1"):
        self.snapshot.mkdir(parents=True)
        hashes = {}

        for name, rows in [
            ("historical_prices.csv",
             "2025-01-02,100,200\n2025-01-03,110,180"),
            ("historical_returns.csv",
             f"2025-01-03,{spy},-0.1"),
        ]:
            file = self.snapshot / name
            file.write_text("Date,SPY,QQQ\n" + rows + "\n")
            hashes[name] = hashlib.sha256(
                file.read_bytes()
            ).hexdigest()

        (self.snapshot / "metadata.json").write_text(
            json.dumps({
                "sha256": hashes,
                "observations": count
            })
        )

    def test_snapshot_first(self):
        self.prepare()
        self.assertAlmostEqual(
            self.load("1").iloc[0]["SPY"], 0.1
        )
        self.download.assert_not_called()

    def test_changed_file(self):
        self.prepare()
        (self.snapshot / "historical_prices.csv").write_text(
            "changed"
        )
        with self.assertRaisesRegex(
            RuntimeError, "integrity check failed"
        ):
            self.load()

    def test_wrong_count(self):
        self.prepare(count=2)
        with self.assertRaisesRegex(
            RuntimeError, "Observation count"
        ):
            self.load()

    def test_wrong_return(self):
        self.prepare(spy="0.5")
        with self.assertRaises(AssertionError):
            self.load()

    def test_offline(self):
        with self.assertRaisesRegex(
            RuntimeError, "snapshot unavailable"
        ):
            self.load()
        self.download.assert_not_called()

    def test_empty_download(self):
        self.download.return_value = pd.DataFrame()
        with self.assertRaisesRegex(
            RuntimeError, "download failed"
        ):
            self.load("1")

    def test_live_calculation(self):
        prices = pd.DataFrame({
            "SPY": [100, 110],
            "QQQ": [200, 180]
        })

        self.download.return_value = pd.concat(
            {"Close": prices}, axis=1
        )

        result = self.load("1")

        self.assertAlmostEqual(result.iloc[0]["SPY"], 0.1)
        self.assertAlmostEqual(result.iloc[0]["QQQ"], -0.1)

    def test_nested_weights(self):
        with self.assertRaisesRegex(
            ValueError, "one-dimensional"
        ):
            construct_portfolio(
                pd.DataFrame([[.01, .02]]),
                [[.5, .5]]
            )
