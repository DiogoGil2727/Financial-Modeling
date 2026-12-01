"""
Streamlit app for the 2270 Financial Modeling group strategy.

The data preparation and backtest functions follow the group notebook, so that
the app and the notebook give the same numbers under the base-case assumptions.
"""

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ============================================================
# SETTINGS (must match the notebook)
# ============================================================

START = "2010-06-01"
END = "2026-11-01"  # exclusive

REIT_TICKER = "O"  # change here (and in the notebook) if the group changes the REIT

USD_ASSETS = [REIT_TICKER, "DBC"]
EUR_ASSETS = ["EUNK.DE", "SXR8.DE", "EUNM.DE", "EXHD.DE"]
BENCHMARK = "EUNL.DE"
FX_TICKER = "EURUSD=X"  # USD per EUR

TARGET_WEIGHTS = {
    "SXR8.DE": 0.30,
    "EXHD.DE": 0.30,
    "EUNK.DE": 0.15,
    "EUNM.DE": 0.15,
    REIT_TICKER: 0.05,
    "DBC": 0.05,
}

ASSET_NAMES = {
    "SXR8.DE": "US equities (S&P 500)",
    "EXHD.DE": "German government bonds",
    "EUNK.DE": "European equities",
    "EUNM.DE": "Emerging market equities",
    REIT_TICKER: f"Real estate ({REIT_TICKER})",
    "DBC": "Commodities (DBC)",
}

REBALANCE_MONTH = 12
INCLUDE_INITIAL_COST = False
COST_BPS_BASE = 10

BUND_URL = (
    "https://api.statistiken.bundesbank.de/rest/data/"
    "BBSSY/D.REN.EUR.A630.000000WT1010.A"
    "?format=csv&lang=en"
)
BUND_COLUMN = "BBSSY.D.REN.EUR.A630.000000WT1010.A"


# ============================================================
# DATA
# ============================================================

@st.cache_data(ttl=24 * 3600, show_spinner="Downloading market data...")
def load_data():
    """Return monthly asset returns, benchmark returns, rf and the start date."""
    portfolio_assets = USD_ASSETS + EUR_ASSETS
    tickers = portfolio_assets + [BENCHMARK, FX_TICKER]

    raw = yf.download(tickers, start=START, end=END,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    prices = raw["Close"].copy()

    missing = [t for t in tickers
               if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise ValueError(f"Failed downloads: {missing}")

    # Convert USD assets into EUR
    prices_eur = prices.copy()
    fx_rates = prices[FX_TICKER].ffill()
    for ticker in USD_ASSETS:
        prices_eur[ticker] = prices[ticker] / fx_rates
    prices_eur = prices_eur.drop(columns=[FX_TICKER])

    # Month-end prices, complete months only
    prices_monthly = prices_eur.resample("ME").last()
    last_complete_month = pd.Timestamp(END) - pd.offsets.MonthEnd(1)
    prices_monthly = prices_monthly[prices_monthly.index <= last_complete_month]

    # Common period
    required = portfolio_assets + [BENCHMARK]
    first_common = (prices_monthly[required]
                    .apply(lambda x: x.first_valid_index())
                    .max())
    prices_common = prices_monthly.loc[first_common:, required].copy()
    if prices_common.isna().any().any():
        raise ValueError("Missing prices after the common start date.")

    returns = prices_common.pct_change(fill_method=None).dropna()

    # Risk-free rate (Bundesbank), lagged one month
    bund = pd.read_csv(BUND_URL)
    date_col = "Unnamed: 0"
    bund[date_col] = pd.to_datetime(bund[date_col], format="mixed",
                                    errors="coerce")
    bund[BUND_COLUMN] = pd.to_numeric(bund[BUND_COLUMN], errors="coerce")
    bund_yield = (bund.dropna(subset=[date_col, BUND_COLUMN])
                  .set_index(date_col)[BUND_COLUMN]
                  .sort_index())
    last_day = (pd.Timestamp(END) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    bund_yield = bund_yield.loc[START:last_day]
    yield_monthly = bund_yield.resample("ME").last() / 100
    rf = (1 + yield_monthly.shift(1)) ** (1 / 12) - 1

    rf = rf.reindex(returns.index)
    if rf.isna().any():
        raise ValueError("Risk-free rate missing for some months.")

    return (returns[portfolio_assets], returns[BENCHMARK], rf,
            prices_common.index[0])


# ============================================================
# BACKTEST (same logic as the notebook, Blocks 3 to 6)
# ============================================================

def simulate_portfolio(asset_returns, target_weights, rebalance_month):
    dates = asset_returns.index
    rebalance_dates = dates[(dates.month == rebalance_month) & (dates < dates[-1])]

    weights_bop = pd.DataFrame(index=dates, columns=asset_returns.columns, dtype=float)
    weights_eop = weights_bop.copy()
    weights_after = weights_bop.copy()
    gross_returns = pd.Series(index=dates, dtype=float, name="Gross_Return")

    w = target_weights.copy()

    for t in dates:
        r = asset_returns.loc[t]
        weights_bop.loc[t] = w
        R = (w * r).sum()
        gross_returns.loc[t] = R
        w_eop = w * (1 + r) / (1 + R)
        weights_eop.loc[t] = w_eop
        w = target_weights.copy() if t in rebalance_dates else w_eop
        weights_after.loc[t] = w

    return {
        "weights_bop": weights_bop,
        "weights_eop": weights_eop,
        "weights_after": weights_after,
        "gross_returns": gross_returns,
        "rebalance_dates": rebalance_dates,
    }


def summarise_trades(trades, cost_bps):
    c = cost_bps / 10_000
    summary = pd.DataFrame({
        "Purchases": trades.clip(lower=0).sum(axis=1),
        "Sales": (-trades).clip(lower=0).sum(axis=1),
    })
    summary["Traded_Volume"] = summary["Purchases"] + summary["Sales"]
    summary["One_Way_Turnover"] = summary["Traded_Volume"] / 2
    summary["Transaction_Cost"] = c * summary["Traded_Volume"]
    return summary


def compute_transaction_costs(weights_eop, weights_after, rebalance_dates,
                              initial_weights, cost_bps, include_initial_cost):
    trades = (weights_after - weights_eop).loc[rebalance_dates]
    turnover = summarise_trades(trades, cost_bps)

    tc_monthly = pd.Series(0.0, index=weights_eop.index, name="Transaction_Cost")
    charge_dates = rebalance_dates + pd.offsets.MonthEnd(1)
    tc_monthly.loc[charge_dates] = turnover["Transaction_Cost"].values

    if include_initial_cost:
        initial_trade = summarise_trades(initial_weights.to_frame().T, cost_bps)
        tc_monthly.iloc[0] += initial_trade["Transaction_Cost"].iloc[0]

    return trades, turnover, tc_monthly


def compute_net_returns(gross_returns, tc_monthly):
    net = (1 + gross_returns) * (1 - tc_monthly) - 1
    net.name = "Net_Return"
    return net


def cumulative_index(returns, start_date, start_value=1.0):
    growth = start_value * (1 + returns).cumprod()
    start = pd.Series([start_value], index=[start_date])
    return pd.concat([start, growth])


def run_backtest(asset_returns, target_weights, cost_bps):
    weights = target_weights[asset_returns.columns]
    sim = simulate_portfolio(asset_returns, weights, REBALANCE_MONTH)
    _, turnover, tc = compute_transaction_costs(
        sim["weights_eop"], sim["weights_after"], sim["rebalance_dates"],
        weights, cost_bps, INCLUDE_INITIAL_COST
    )
    net = compute_net_returns(sim["gross_returns"], tc)
    return net, turnover


# ============================================================
# PERFORMANCE MEASURES
# ============================================================

def performance_measures(returns, benchmark, rf):
    """Monthly inputs. Everything is annualised except beta."""
    excess = returns - rf
    bench_excess = benchmark - rf
    active = returns - benchmark

    beta = excess.cov(bench_excess) / bench_excess.var()
    tracking_error = active.std() * np.sqrt(12)

    return {
        "Annualised average return": returns.mean() * 12,
        "Compound annual growth rate": (1 + returns).prod() ** (12 / len(returns)) - 1,
        "Annualised volatility": returns.std() * np.sqrt(12),
        "Sharpe ratio": excess.mean() / excess.std() * np.sqrt(12),
        "Alpha (annualised)": (excess.mean() - beta * bench_excess.mean()) * 12,
        "Beta": beta,
        "Information ratio": (active.mean() * 12 / tracking_error
                              if tracking_error > 0 else np.nan),
        "Maximum drawdown": max_drawdown(returns),
    }


def max_drawdown(returns):
    wealth = np.concatenate([[1.0], (1 + returns).cumprod().to_numpy()])
    return (wealth / np.maximum.accumulate(wealth) - 1).min()


PERCENT_ROWS = [
    "Annualised average return", "Compound annual growth rate",
    "Annualised volatility", "Alpha (annualised)", "Maximum drawdown",
]


def format_table(table):
    out = table.astype(object)
    for row in table.index:
        fmt = "{:.2%}" if row in PERCENT_ROWS else "{:.2f}"
        out.loc[row] = [("n/a" if pd.isna(v) else fmt.format(v))
                        for v in table.loc[row]]
    return out


# ============================================================
# INTERFACE
# ============================================================

def main():
    st.set_page_config(page_title="Multi-Asset Strategy Backtest", layout="wide")
    st.title("Multi-Asset Strategy: Backtest")
    st.caption("Long-only portfolio in EUR, rebalanced annually at the end of "
               f"December. Benchmark: MSCI World ETF ({BENCHMARK}).")

    st.sidebar.header("Assumptions")
    st.sidebar.subheader("Target weights (%)")
    chosen = {}
    for ticker, weight in TARGET_WEIGHTS.items():
        chosen[ticker] = st.sidebar.number_input(
            ASSET_NAMES[ticker], min_value=0, max_value=100,
            value=int(round(weight * 100)), step=5, key=ticker
        )
    cost_bps = st.sidebar.slider("Transaction cost (bps per euro traded)",
                                 0, 100, COST_BPS_BASE, step=5)

    total = sum(chosen.values())
    st.sidebar.write(f"Total: **{total}%**")
    if total != 100:
        st.error(f"The weights must add up to 100% (currently {total}%).")
        st.stop()

    try:
        asset_returns, benchmark, rf, start_date = load_data()
    except Exception as error:
        st.error(f"Could not load the data. Please try again later. ({error})")
        st.stop()

    user_weights = pd.Series(chosen, dtype=float) / 100
    base_weights = pd.Series(TARGET_WEIGHTS)

    user_net, turnover = run_backtest(asset_returns, user_weights, cost_bps)
    base_net, _ = run_backtest(asset_returns, base_weights, COST_BPS_BASE)

    series = {
        "Your portfolio": user_net,
        "Proposed strategy": base_net,
        "Benchmark": benchmark,
    }

    st.subheader("Cumulative performance (start = 1 EUR)")
    st.line_chart(pd.DataFrame({
        name: cumulative_index(r, start_date) for name, r in series.items()
    }))

    st.subheader("Performance measures (net of transaction costs)")
    table = pd.DataFrame({
        name: performance_measures(r, benchmark, rf)
        for name, r in series.items()
    })
    st.table(format_table(table))

    st.write(f"Average traded volume per rebalancing: "
             f"**{turnover['Traded_Volume'].mean():.2%}**")

    st.caption(
        f"Sample: {asset_returns.index[0]:%b %Y} to "
        f"{asset_returns.index[-1]:%b %Y} ({len(asset_returns)} monthly returns). "
        "Prices: Yahoo Finance, adjusted. Risk-free rate: German 10-year yield "
        "(Deutsche Bundesbank), lagged one month. Past performance does not "
        "guarantee future results."
    )


main()
