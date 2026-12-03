# Portfolio Investment Agent

Research app for historical DJIA portfolios. It downloads daily prices and compares portfolio strategies with SPY and DIA.

Backtests use the DJIA members eligible on each decision date. Coverage is 2020-08-31 through 2026-12-03, from the S&P Dow Jones Indices announcements cited in `data/djia.py`. The app does not keep today's fixed constituent list as a second backtest mode. Dates outside that coverage are rejected. Market Explorer still shows the current Dow 30.

A removed stock is sold at the next monthly decision by equal-weight rebalancing, momentum, and the LLM strategies. Buy and hold keeps the stocks bought on the opening date. If yfinance has no price history for a constituent, that ticker is left out of every strategy. The results name it. The exclusion can bias performance, and no replacement is added. A network or rate-limit failure stops the backtest instead of dropping the stock. A few missing days omit those sessions only; a stock that is already held is not sold because one close is missing. DowDuPont (DWDP) and United Technologies (UTX) have no Yahoo history, which is why membership before 2020-08-31 is not encoded.

## Run

```bash
uv sync
uv run streamlit run app.py
uv run python -m unittest discover tests
```

## LLM strategies

Select an LLM strategy in Backtesting. Set the model ID. Paste an OpenAI API key into the password field, or export `OPENAI_API_KEY` and leave the field empty. The key stays in the Streamlit session and is not saved.

The model receives the last 61 scaled closing prices for each stock. Identified strategies also receive the ticker and company name. Anonymized strategies do not. Fully invested strategies allocate only to the selected stocks. CASH Allowed strategies may also allocate to cash.

The model is asked to grow portfolio value over about one month while considering the risk of losses. It is told that the portfolio is reviewed at the next monthly decision and that trades cost 0.1%. CASH Allowed strategies are also told that cash earns zero interest.

Python rejects invalid asset IDs and weights that are negative, nonfinite, or total zero. It then scales the accepted weights so they sum to 1. The original model response and the scaled weights are both stored on the Langfuse decision.

Tracing is optional. Export these before starting the app to send one Langfuse trace per LLM backtest:

```bash
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_BASE_URL="https://cloud.langfuse.com"
```

Leave them unset to run without tracing. The OpenAI key is not sent to Langfuse. Anonymized prompts still omit tickers; the ticker mapping is stored only on the trace. Token usage is recorded when the model response includes it, and Langfuse can price known models from that usage.

## Layout

- `data/` defines the current Dow 30 catalogue used by Market Explorer, the verified DJIA membership used by backtests, and the price download.
- `strategies/` decide target portfolio weights. They do not trade or account for fees.
- `backtesting/` simulates those weights: trades, the 0.1% fee, dividends, cash, and benchmarks.
- `ui/` is the Streamlit interface. `app.py` starts it.

Buy and hold allocates once. Equal-weight monthly rebalancing and momentum are asked for new weights on the opening session and on the first common session of each later month.
