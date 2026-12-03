"""Historical DJIA membership and the decisions that use it."""

from __future__ import annotations

import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from backtesting.engine import BENCHMARKS, load_backtest_inputs, simulate
from data.djia import constituents_available, constituents_for_range, get_djia_constituents
from data.market import MarketDataError, PriceHistoryUnavailable, download_daily_history
from strategies.equal_weight import buy_and_hold_decision, monthly_rebalance_decision

_BASELINE = frozenset(
    {
        "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS", "DOW",
        "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM",
        "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "V", "VZ", "WBA", "WMT",
    }
)


def _frames(start: date, end: date):
    symbols = constituents_for_range(start, end)
    index = pd.bdate_range(start, end)
    columns = list(symbols) + ["SPY", "DIA"]
    prices = pd.DataFrame(100.0, index=index, columns=columns)
    dividends = pd.DataFrame(0.0, index=index, columns=columns)
    return symbols, prices, dividends


class DjiaTests(unittest.TestCase):
    def test_membership_changes_on_the_effective_dates(self) -> None:
        baseline = set(get_djia_constituents(date(2023, 1, 3)))
        self.assertEqual(baseline, _BASELINE)
        self.assertEqual(set(get_djia_constituents(date(2024, 2, 25))), baseline)
        amazon = (baseline - {"WBA"}) | {"AMZN"}
        self.assertEqual(set(get_djia_constituents(date(2024, 2, 26))), amazon)
        november = (amazon - {"INTC", "DOW"}) | {"NVDA", "SHW"}
        self.assertEqual(set(get_djia_constituents(date(2024, 11, 8))), november)
        self.assertEqual(set(get_djia_constituents(date(2026, 6, 29))), (november - {"VZ"}) | {"GOOGL"})
        self.assertNotIn("WBA", constituents_for_range(date(2024, 2, 26), date(2024, 12, 31)))
        with self.assertRaisesRegex(ValueError, "2020-08-31"):
            get_djia_constituents(date(2020, 8, 30))

    def test_missing_history_is_excluded_and_download_errors_are_not(self) -> None:
        day = date(2024, 1, 2)
        available = constituents_available(day, set(get_djia_constituents(day)) - {"WBA"})
        self.assertEqual(len(available), 29)
        self.assertNotIn("WBA", available)

        start, end = date(2024, 1, 1), date(2024, 1, 31)
        index = pd.bdate_range("2024-01-02", periods=3)

        def bars(symbol, download_start, download_end):
            del symbol, download_start, download_end
            return pd.DataFrame({"Close": 10.0, "Dividends": 0.0}, index=index)

        def missing_wba(symbol, download_start, download_end):
            if symbol == "WBA":
                raise PriceHistoryUnavailable(symbol, download_start, download_end)
            return bars(symbol, download_start, download_end)

        with patch("backtesting.engine.download_daily_history", side_effect=missing_wba):
            selected, prices, _dividends, excluded = load_backtest_inputs(
                ["AAPL", "WBA"], start, end, 10_000.0
            )
        self.assertEqual(excluded, ("WBA",))
        self.assertEqual(selected, ("AAPL",))
        self.assertNotIn("WBA", prices.columns)
        self.assertTrue(set(BENCHMARKS).issubset(prices.columns))

        def fail_aapl(symbol, download_start, download_end):
            if symbol == "AAPL":
                raise MarketDataError("Could not download prices for AAPL.")
            return bars(symbol, download_start, download_end)

        with patch("backtesting.engine.download_daily_history", side_effect=fail_aapl):
            with self.assertRaises(MarketDataError) as caught:
                load_backtest_inputs(["AAPL", "MSFT"], start, end, 10_000.0)
        self.assertNotIsInstance(caught.exception, PriceHistoryUnavailable)

        def nothing(symbol, download_start, download_end):
            raise PriceHistoryUnavailable(symbol, download_start, download_end)

        with patch("backtesting.engine.download_daily_history", side_effect=nothing):
            with self.assertRaisesRegex(MarketDataError, "No DJIA constituent"):
                load_backtest_inputs(["AAPL"], start, end, 10_000.0)

        def history_error(status):
            error = Exception(f"HTTP Error {status}")
            error.response = type("Response", (), {"status_code": status})()
            return error

        class _Ticker:
            def __init__(self, symbol):
                self.symbol = symbol

            def history(self, **_kwargs):
                raise history_error(404 if self.symbol == "WBA" else 429)

        with patch("data.market.yf.Ticker", _Ticker):
            with self.assertRaises(PriceHistoryUnavailable):
                download_daily_history("WBA", start, end)
            with self.assertRaises(MarketDataError) as caught:
                download_daily_history("AAPL", start, end)
        self.assertNotIsInstance(caught.exception, PriceHistoryUnavailable)

    def test_monthly_trades_membership_changes_and_buy_and_hold_does_not(self) -> None:
        start, end = date(2024, 1, 1), date(2024, 3, 4)
        symbols, prices, dividends = _frames(start, end)
        monthly = simulate(
            prices, dividends, symbols, 10_000.0, start, end,
            monthly_rebalance_decision, get_djia_constituents,
        )
        held = simulate(
            prices, dividends, symbols, 10_000.0, start, end,
            buy_and_hold_decision, get_djia_constituents,
        )
        wba_sells = [trade.date.date() for trade in monthly.transactions if trade.symbol == "WBA" and trade.side == "SELL"]
        amzn_buys = [trade.date.date() for trade in monthly.transactions if trade.symbol == "AMZN" and trade.side == "BUY"]
        self.assertEqual(wba_sells, [date(2024, 3, 1)])
        self.assertEqual(amzn_buys, [date(2024, 3, 1)])
        self.assertEqual({trade.date.date() for trade in held.transactions}, {prices.index[0].date()})
        self.assertIn("WBA", {item.symbol for item in held.holdings})
        self.assertNotIn("AMZN", {item.symbol for item in held.holdings})
        self.assertTrue(monthly.values.index.equals(held.values.index))

    def test_missing_close_for_a_held_stock_skips_that_session(self) -> None:
        start, end = date(2024, 1, 1), date(2024, 3, 4)
        symbols, prices, dividends = _frames(start, end)
        prices.loc[prices.index < "2024-02-26", "AMZN"] = float("nan")
        prices.loc[pd.Timestamp("2024-02-27"), "WBA"] = float("nan")
        prices.loc[pd.Timestamp("2024-03-04"), "WBA"] = float("nan")
        monthly = simulate(
            prices, dividends, symbols, 10_000.0, start, end,
            monthly_rebalance_decision, get_djia_constituents,
        )
        held = simulate(
            prices, dividends, symbols, 10_000.0, start, end,
            buy_and_hold_decision, get_djia_constituents,
        )
        self.assertTrue(monthly.values.index.equals(held.values.index))
        reported = set(held.values.index)
        self.assertIn(prices.index[0], reported)
        self.assertNotIn(pd.Timestamp("2024-02-27"), reported)
        self.assertNotIn(pd.Timestamp("2024-03-04"), reported)
        self.assertIn("WBA", {item.symbol for item in held.holdings})
        self.assertEqual({trade.date.date() for trade in held.transactions}, {prices.index[0].date()})
        last = held.values.index[-1]
        wba = next(item for item in held.holdings if item.symbol == "WBA")
        self.assertEqual(wba.price, prices.loc[last, "WBA"])
        self.assertAlmostEqual(
            held.values["Portfolio"].iloc[-1],
            sum(item.market_value for item in held.holdings) + held.cash,
        )


if __name__ == "__main__":
    unittest.main()
