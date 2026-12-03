"""Methodology text for the strategies shown in the Backtesting tab."""

import textwrap

import streamlit as st

from backtesting.engine import BENCHMARKS, FEE_RATE
from data.djia import COVERED_END, COVERED_START
from strategies.llm import LLM_STRATEGIES
from strategies.momentum import MOMENTUM_LOOKBACK

BUY_AND_HOLD = "Equal Weight Buy & Hold"
MONTHLY_REBALANCE = "Equal Weight Monthly Rebalancing"
MOMENTUM = "Momentum Monthly"


def show_strategy_methodology(strategies: list[str]) -> None:
    if not strategies:
        st.caption("Select a strategy.")
        return
    _show_universe()
    if BUY_AND_HOLD in strategies:
        if len(strategies) > 1:
            st.markdown(f"**{BUY_AND_HOLD}**")
        _show_buy_and_hold_methodology()
    if MONTHLY_REBALANCE in strategies:
        if len(strategies) > 1:
            st.markdown(f"**{MONTHLY_REBALANCE}**")
        _show_monthly_methodology()
    if MOMENTUM in strategies:
        if len(strategies) > 1:
            st.markdown(f"**{MOMENTUM}**")
        _show_momentum_methodology()
    if any(name in LLM_STRATEGIES for name in strategies):
        if len(strategies) > 1:
            st.markdown("**LLM strategies**")
        _show_llm_methodology()


def _show_universe() -> None:
    st.markdown(
        textwrap.dedent(
            f"""
The backtest uses historical DJIA membership on each decision date, from {COVERED_START.isoformat()} through {COVERED_END.isoformat()}. It does not use a fixed list of today's constituents. Dates outside that coverage are rejected.

Membership changes are effective before the open. Amazon replaced Walgreens on 2024-02-26. NVIDIA replaced Intel, and Sherwin-Williams replaced Dow, on 2024-11-08. Alphabet replaced Verizon on 2026-06-29. Verizon was a member before that date. Alphabet was not a member during 2023–2024.

Equal-weight monthly rebalancing, momentum, and the LLM strategies sell a removed stock at the next scheduled monthly decision and can buy a new member then. An index change between decision dates does not create a trade. Equal Weight Buy & Hold buys the members eligible on the opening date and keeps those holdings until the end date. That set has 30 stocks when every member has a price history, and fewer when a member was excluded.

A reported session needs a positive close for both benchmarks, for every stock eligible that day, and for every stock eligible on an earlier reported session. A missing close skips that session. Prices come from yfinance. A constituent with no price history at all is left out of every strategy, named in the results, and not replaced. That exclusion can bias the results. A network or rate-limit failure stops the backtest. A few missing days omit those sessions only, and a held stock is not sold because one close is missing.
"""
        ).strip()
    )


def _show_buy_and_hold_methodology() -> None:
    fee = f"{FEE_RATE:.1%}"
    benchmarks = " and ".join(BENCHMARKS)
    st.markdown(
        textwrap.dedent(
            f"""
The portfolio buys the DJIA stocks eligible on the opening date and holds those same stocks through the selected end date.

**Allocation.** Initial capital is split equally. Each selected stock is allocated initial capital divided by the number of stocks.

**Execution.** Shares are bought at the closing price on the first session in the requested range when every stock eligible that day and both benchmarks have a positive close. Nothing is bought or sold after that session. Fractional shares are allowed, and the share count does not change. There is no rebalancing.

**Fees.** Each purchase pays a {fee} fee, deducted from the cash allocated to that purchase before the share count is calculated. {benchmarks} use the same fee. Each benchmark is bought with the full initial capital, so its fee is {fee} of initial capital. The portfolio's fees add up to the same amount.

**Prices.** Positions are valued with the split-adjusted close from the market-data download (`Close`, requested with `auto_adjust=False`). Share counts are not changed again on split dates, because those closes are already split-adjusted. Dividend-adjusted close is not used.

**Dividends.** Cash dividends come from the `Dividends` column of the same download, in split-adjusted dollars per share. They are added as cash and are not reinvested. If that ex-date is not a reported session, the cash is included from the next reported session. A dividend on the purchase session is not received, because the order is filled at that session's close. Dividends are not also embedded in the price, so each dividend is counted once.

**Benchmarks.** {benchmarks} are not holdings. Each is a separate buy-and-hold of the same initial capital, purchased on the same session, with the same fee and dividend treatment.

**Reported sessions.** A session appears only when both benchmarks, the stocks eligible that day, and the stocks eligible on an earlier reported session have a positive close. A missing close skips that session rather than being filled in.

**Statistics.** Total return is final value divided by initial capital, minus one, so the purchase fee reduces it. Maximum drawdown is the lowest value of value / running peak minus one. It is zero when value never declines. The running peak starts at the post-fee purchase value.

**Limitations.** The simulation has no taxes, slippage, borrowing, or interest on dividend cash. It does not reinvest dividends, rebalance, short, or optimize weights. Results depend on Yahoo Finance for the requested range.
"""
        ).strip()
    )


def _show_monthly_methodology() -> None:
    fee = f"{FEE_RATE:.1%}"
    benchmarks = " and ".join(BENCHMARKS)
    st.markdown(
        textwrap.dedent(
            f"""
The portfolio opens in the DJIA stocks eligible that day, then returns to equal weights across the stocks eligible at the first common session of each later month. A stock that is no longer eligible receives weight zero and is sold. A newly eligible stock can be bought.

**Opening trade.** Initial capital is split equally. Shares are bought at the close on the first session in the requested range when every stock eligible that day and both benchmarks have a positive close. A {fee} fee is deducted from each allocation before the share count is calculated. Fractional shares are allowed. That session is not a rebalance.

**Rebalance.** At the close of the first common session of each later calendar month, every stock eligible that day is set to the same market value. The target uses the whole portfolio, including dividend cash. Overweight stocks are sold and underweight stocks are bought. A month with no common session is skipped. Nothing is traded after the selected end date.

**Fees.** A {fee} fee is charged on the amount actually traded, on both buys and sells. A buy uses the opening-trade rule: the fee comes out of the cash spent, and the shares are the remainder divided by the close. A sale pays the fee out of the proceeds. A holding that is not traded pays no fee. Share quantities are solved so the fees can be paid from available cash, without spending more cash than is on hand and without selling more shares than are held.

**Prices and dividends.** Positions are valued with the split-adjusted close (`Close`, requested with `auto_adjust=False`). Dividend cash comes from the `Dividends` column of the same download and is not also embedded in the close. Cash is held until the next rebalance, then included in the target. A dividend on the opening session is not received. A dividend on a rebalance session belongs to the shares held before that trade. If the ex-date is not a reported session, the cash is included on the next reported session.

**Benchmarks.** {benchmarks} are not holdings and are not rebalanced. Each is a separate buy-and-hold of the full initial capital, purchased on the opening session, with the same fee and dividend treatment.

**Reported sessions.** A session appears only when both benchmarks, the stocks eligible that day, and the stocks eligible on an earlier reported session have a positive close. A missing close skips that session rather than being filled in.

**Statistics.** Total return is final value divided by initial capital, minus one. Maximum drawdown is the lowest value of value / running peak minus one. It is zero when value never declines. The running peak starts at the post-fee opening value.

**Limitations.** The simulation has no taxes, slippage, borrowing, or interest on cash. It does not rebalance daily or yearly, short, or optimize weights. Results depend on Yahoo Finance for the requested range.
"""
        ).strip()
    )


def _show_momentum_methodology() -> None:
    fee = f"{FEE_RATE:.1%}"
    benchmarks = " and ".join(BENCHMARKS)
    st.markdown(
        textwrap.dedent(
            f"""
The portfolio holds the two strongest DJIA stocks eligible on the decision date and replaces that pair at the first common session of each later month. Only members eligible that day are ranked.

**Signal.** A stock's momentum is its last completed close divided by the close {MOMENTUM_LOOKBACK} trading sessions earlier, minus one. Only sessions strictly before the execution date are used. The execution close is not part of the ranking. The two highest returns are selected, even when both are negative. Equal returns are ordered alphabetically by ticker.

**Execution.** The first trade is at the close of the same opening session as the other strategies. Momentum for that trade comes from sessions before the opening, including history downloaded before the selected start date. Later trades are at the close of the first common session of each new month. A stock that leaves the top two is sold. A stock that stays is traded back to half of the portfolio. Nothing is traded after the selected end date.

**Allocation and fees.** Each winner receives half of the portfolio, including dividend cash already received. Fractional shares are allowed. Buys and sells pay a {fee} fee on the amount traded. A buy deducts the fee from the cash spent. A sale deducts the fee from the proceeds. The trade cannot spend more cash than is available or sell more shares than are held.

**Prices and dividends.** Positions use the split-adjusted close (`Close`, requested with `auto_adjust=False`). Dividend cash comes from the `Dividends` column and is not also embedded in the close. Cash is held until the next rebalance. A dividend on the opening session is not received. A dividend on a rebalance session belongs to the shares held before that trade. Sessions downloaded only for the lookback are excluded from valuation, dividends, benchmarks, and reported performance.

**Benchmarks.** {benchmarks} are not holdings and are not ranked. Each is a separate buy-and-hold of the full initial capital, purchased on the opening session, with the same fee and dividend treatment as the other strategies.

**Reported sessions.** A session appears only when both benchmarks, the stocks eligible that day, and the stocks eligible on an earlier reported session have a positive close. A missing close skips that session rather than being filled in. If a stock does not have {MOMENTUM_LOOKBACK} completed sessions before an execution date, the backtest stops instead of shortening the lookback.

**Statistics.** Total return is final value divided by initial capital, minus one. Maximum drawdown is the lowest value of value / running peak minus one. It is zero when value never declines. The running peak starts at the post-fee opening value.

**Limitations.** The simulation has no taxes, slippage, borrowing, interest on cash, stop-loss, or cash held back because momentum is negative. It always holds two stocks, does not search for a better lookback, and does not rebalance daily or yearly. Weights can drift after the last rebalance. Results depend on Yahoo Finance for the requested range and the preceding lookback.
"""
        ).strip()
    )


def _show_llm_methodology() -> None:
    st.markdown(
        textwrap.dedent(
            """
The model chooses weights at the opening close and at the first common close of each later month. It sees only the stocks eligible that day, and only closes from before that day. Each stock contributes one scaled series: the last 60 completed sessions, plus the close that starts that window. Each series begins at 100. The request contains no dates and no raw prices. Identified requests use the company name as of that date.

The model is asked to grow portfolio value over about one month while considering the risk of losses. It is told that the portfolio is reviewed at the next monthly decision and that purchases and sales cost 0.1% of the traded amount. CASH Allowed strategies are also told that cash earns zero interest and may receive any share of the portfolio.

Identified strategies also send the ticker and company name. Anonymized strategies send only a synthetic ID, such as A01, and the scaled series. Fully invested strategies cannot hold cash. CASH Allowed strategies may put any share of the portfolio in cash, including all of it.

Python rejects an unknown or missing ID, a negative or nonfinite weight, and a total of zero. It then divides the remaining weights by their total so they sum to 1. It also rejects cash when the strategy is fully invested. A rejected response stops the backtest. Accepted weights then use the same fees, dividends, and benchmarks as the other strategies.
"""
        ).strip()
    )
