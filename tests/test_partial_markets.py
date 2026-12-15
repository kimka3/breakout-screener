"""A market is published as a unit, never as a misleading zero-hit result."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from test_combined import long_history
from test_screener import report_payload, screener
import monthly_breakout


TICKERS = {"sp500": "TEST", "kospi": "005930", "kosdaq150": "196170"}


class PartialMarketTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frames = {market: long_history() for market in TICKERS}
        for frame in self.frames.values():
            # Make the September daily crossing independent of the August monthly hit.
            frame.loc["2026-09-11", ["High", "Close", "Adj Close", "Volume"]] = [4, 3, 3, 300]

    def run_scan(self, failed_loaders=()):
        args = ["sp500_breakout.py", "--market", "all", "--with-monthly",
                "--date", "2026-09-13", "--ma", "3", "--min-turnover", "0", "--no-cache",
                "--out", str(self.root / "daily.csv"), "--monthly-out", str(self.root / "monthly.csv"),
                "--html", str(self.root / "report.html"), "--summary", str(self.root / "summary.txt")]

        def download(tickers, *args, market, **kwargs):
            if isinstance(self.frames[market], Exception):
                raise self.frames[market]
            return {tickers[0]: self.frames[market]}

        with ExitStack() as stack:
            for market, ticker in TICKERS.items():
                loader = Mock(return_value=pd.DataFrame(
                    {"ticker": [ticker], "name": ["Fixture"], "sector": [""]}))
                if market in failed_loaders:
                    loader.side_effect = SystemExit("provider failed")
                stack.enter_context(patch.dict(screener.MARKETS[market], {"loader": loader}))
            with patch.object(sys, "argv", args), \
                 patch.object(screener, "download_prices", side_effect=download), \
                 patch.object(screener, "fetch_fundamentals", return_value={}) as self.funda, \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return screener.main()

    def assert_partial(self, failed_market):
        healthy = set(TICKERS) - {failed_market}
        label = screener.MARKETS[failed_market]["label"]
        expected_tickers = {screener.MARKETS[m]["to_yahoo"](TICKERS[m]) for m in healthy}
        self.assertEqual(set(self.funda.call_args.args[0]), expected_tickers)
        payload = report_payload(self.root / "report.html")
        self.assertEqual([s["id"] for s in payload["screens"]], ["daily", "monthly"])
        for screen in payload["screens"]:
            with self.subTest(screen=screen["id"]):
                self.assertEqual({m["id"] for m in screen["markets"]}, healthy)
                self.assertEqual({h["market"] for h in screen["hits"]}, healthy)
                unavailable, = screen["unavailableMarkets"]
                self.assertEqual(unavailable["id"], failed_market)
                self.assertEqual(unavailable["label"], label)
                self.assertTrue(unavailable["reason"])
                csv = pd.read_csv(self.root / (screen["id"] + ".csv"))
                self.assertEqual(set(csv.market), healthy)
                for market in screen["markets"]:
                    # In these cases only one Korean exchange is available for RS.
                    self.assertEqual(market["rsUniverse"], market["label"])
                    self.assertEqual(market["rsUniverseSize"], 1)
        summary = (self.root / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("부분 갱신", summary)
        self.assertIn(label, summary)
        self.assertNotIn(label + " · 기준", summary)

    def test_loader_exit_keeps_healthy_markets(self):
        self.assertEqual(self.run_scan({"kosdaq150"}), 0)
        self.assert_partial("kosdaq150")

    def test_price_timeout_is_isolated_without_publishing_provider_details(self):
        detail = "internal-provider-request-url"
        self.frames["kospi"] = TimeoutError(detail)
        self.assertEqual(self.run_scan(), 0)
        self.assert_partial("kospi")
        for name in ["report.html", "summary.txt"]:
            self.assertNotIn(detail, (self.root / name).read_text(encoding="utf-8"))

    def test_degraded_monthly_scan_excludes_both_strategies_and_rs(self):
        scan = monthly_breakout.scan_monthly_market

        def degraded(prices, meta, market, *args, **kwargs):
            rows, charts, summary = scan(prices, meta, market, *args, **kwargs)
            if market == "kospi":
                summary["degraded"] = True
            return rows, charts, summary

        with patch.object(monthly_breakout, "scan_monthly_market", side_effect=degraded):
            self.assertEqual(self.run_scan(), 0)
        self.assert_partial("kospi")

    def test_failed_daily_evaluation_discards_already_computed_monthly_hits(self):
        self.frames["kospi"].loc["2026-09-11", "Volume"] = float("nan")
        self.assertEqual(self.run_scan(), 0)
        self.assert_partial("kospi")

    def test_one_valid_market_with_zero_hits_is_publishable(self):
        frame = self.frames["sp500"]
        frame.loc["2026-08", "Volume"] = 0
        frame.loc["2026-09-11", "Volume"] = 100
        self.assertEqual(self.run_scan({"kospi", "kosdaq150"}), 0)
        self.funda.assert_not_called()
        for screen in report_payload(self.root / "report.html")["screens"]:
            self.assertEqual(screen["hits"], [])
            self.assertEqual([m["id"] for m in screen["markets"]], ["sp500"])
            self.assertEqual({m["id"] for m in screen["unavailableMarkets"]}, {"kospi", "kosdaq150"})
            self.assertTrue(pd.read_csv(self.root / (screen["id"] + ".csv")).empty)

    def test_no_valid_markets_preserves_all_previous_files(self):
        files = ["daily.csv", "monthly.csv", "report.html", "report.artifact.html", "summary.txt"]
        for name in files:
            (self.root / name).write_bytes(b"previous")
        self.assertNotEqual(self.run_scan(set(TICKERS)), 0)
        self.funda.assert_not_called()
        for name in files:
            self.assertEqual((self.root / name).read_bytes(), b"previous")
