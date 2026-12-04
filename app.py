"""
Streamlit app for the 2270 Financial Modeling group strategy.

The backtest and performance functions are copied from the group notebook, so
that the app and the notebook give the same numbers under the same assumptions.
"""

import calendar
import time

import altair as alt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
import yfinance as yf

# ============================================================
# SETTINGS (must match the notebook)
# ============================================================

START = "2010-12-01"
END = "2026-11-01"  # exclusive

REIT_TICKER = "PLD"  # Prologis (group decision)

USD_ASSETS = [REIT_TICKER, "DBC"]
EUR_ASSETS = ["EUNK.DE", "SXR8.DE", "EUNM.DE", "EXHD.DE"]
BENCHMARK = "EUNL.DE"
BOND_TICKER = "EXHD.DE"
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
    REIT_TICKER: "Real estate (Prologis)",
    "DBC": "Commodities (DBC)",
}

REBALANCE_MONTH = 12
NO_REBALANCING = 0  # no month equals 0, so the portfolio is never rebalanced
INCLUDE_INITIAL_COST = False
COST_BPS_BASE = 10
COST_SCENARIOS_BPS = [0, 10, 25, 50]
BLEND_WEIGHTS = {BENCHMARK: 0.70, BOND_TICKER: 0.30}

PERIODS_PER_YEAR = 12
NW_LAGS = 6
MIN_MONTHS = 36  # shortest sample the user can choose

# Add the public links after publishing (they are then shown in the app)
GITHUB_URL = "https://github.com/DiogoGil2727/Financial-Modeling"
APP_URL = "https://financial-modeling-nova-sbe.streamlit.app"

BUND_URL = (
    "https://api.statistiken.bundesbank.de/rest/data/"
    "BBSSY/D.REN.EUR.A630.000000WT1010.A"
    "?format=csv&lang=en"
)
BUND_COLUMN = "BBSSY.D.REN.EUR.A630.000000WT1010.A"


# ============================================================
# DATA (same steps as the notebook)
# ============================================================

def download_prices(tickers, attempts=3):
    """Adjusted daily closes. Retries because Yahoo sometimes rate-limits."""
    problem = "no data returned"
    for attempt in range(attempts):
        try:
            raw = yf.download(tickers, start=START, end=END,
                              auto_adjust=True, progress=False)
            if not raw.empty:
                prices = raw["Close"].copy()
                missing = [t for t in tickers
                           if t not in prices.columns or prices[t].dropna().empty]
                if not missing:
                    return prices
                problem = f"failed downloads: {missing}"
        except Exception as error:  # network or Yahoo-side error
            problem = str(error)
        if attempt < attempts - 1:
            time.sleep(2 ** (attempt + 1))
    raise ValueError(f"Yahoo Finance: {problem}")


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading market data...")
def load_data():
    """Return monthly returns (EUR), the monthly risk-free rate and the start date."""
    portfolio_assets = USD_ASSETS + EUR_ASSETS
    prices = download_prices(portfolio_assets + [BENCHMARK, FX_TICKER])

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
    bund = None
    for attempt in range(3):
        try:
            bund = pd.read_csv(BUND_URL)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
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

    return returns, rf, prices_common.index[0]


# ============================================================
# BACKTEST (copied from the notebook, Blocks 3 to 6)
# ============================================================

def simulate_portfolio(asset_returns, target_weights, rebalance_month):
    dates = asset_returns.index

    # The last month is excluded: there is no following month for new weights
    rebalance_dates = dates[(dates.month == rebalance_month) & (dates < dates[-1])]

    weights_bop = pd.DataFrame(index=dates, columns=asset_returns.columns, dtype=float)
    weights_eop = weights_bop.copy()      # end of month, before rebalancing
    weights_after = weights_bop.copy()    # end of month, after rebalancing
    gross_returns = pd.Series(index=dates, dtype=float, name="Gross_Return")

    w = target_weights.copy()  # initial allocation = target weights

    for t in dates:
        r = asset_returns.loc[t]          # returns of month t

        # Weights held during month t (decided at the end of t-1)
        weights_bop.loc[t] = w

        # Gross portfolio return of month t
        R = (w * r).sum()
        gross_returns.loc[t] = R

        # Weight drift: each asset grows with its own return
        w_eop = w * (1 + r) / (1 + R)
        weights_eop.loc[t] = w_eop

        # Weights for next month: reset to target at a rebalancing date
        if t in rebalance_dates:
            w = target_weights.copy()
        else:
            w = w_eop

        weights_after.loc[t] = w

    return {
        "weights_bop": weights_bop,
        "weights_eop": weights_eop,
        "weights_after": weights_after,
        "gross_returns": gross_returns,
        "rebalance_dates": rebalance_dates,
    }


def summarise_trades(trades, cost_bps):
    c = cost_bps / 10_000  # cost per euro traded (10 bps -> 0.0010)

    summary = pd.DataFrame({
        "Purchases": trades.clip(lower=0).sum(axis=1),
        "Sales": (-trades).clip(lower=0).sum(axis=1),
    })
    summary["Traded_Volume"] = summary["Purchases"] + summary["Sales"]  # sum |Delta_i|
    summary["One_Way_Turnover"] = summary["Traded_Volume"] / 2
    summary["Transaction_Cost"] = c * summary["Traded_Volume"]          # cost on BOTH sides
    return summary


def compute_transaction_costs(weights_eop, weights_after, rebalance_dates,
                              initial_weights, cost_bps, include_initial_cost):
    # Weight changes at every month-end (zero when there is no rebalancing)
    trades_all = weights_after - weights_eop
    no_rebal = trades_all.drop(rebalance_dates)
    assert no_rebal.abs().max().max() < 1e-12, "Trades found outside rebalancing dates"

    trades = trades_all.loc[rebalance_dates]
    turnover = summarise_trades(trades, cost_bps)

    # Monthly cost series: charged in the month after each rebalancing
    tc_monthly = pd.Series(0.0, index=weights_eop.index, name="Transaction_Cost")
    charge_dates = rebalance_dates + pd.offsets.MonthEnd(1)
    tc_monthly.loc[charge_dates] = turnover["Transaction_Cost"].values

    # Optional: cost of the initial purchase, charged in the first month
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


def run_backtest(asset_returns, target_weights, rebalance_month, cost_bps,
                 include_initial_cost, benchmark_returns, risk_free_rate, start_date):
    for name, series in [("Benchmark", benchmark_returns), ("Risk-free rate", risk_free_rate)]:
        assert series.index.equals(asset_returns.index), f"{name} dates do not match"

    sim = simulate_portfolio(asset_returns, target_weights, rebalance_month)

    trades, turnover, tc = compute_transaction_costs(
        sim["weights_eop"], sim["weights_after"], sim["rebalance_dates"],
        target_weights, cost_bps, include_initial_cost
    )

    results = pd.DataFrame({
        "Gross_Return": sim["gross_returns"],
        "Transaction_Cost": tc,
        "Net_Return": compute_net_returns(sim["gross_returns"], tc),
        "Benchmark_Return": benchmark_returns,
        "Risk_Free_Rate": risk_free_rate,
    })
    results.index.name = "Date"

    cumulative = pd.DataFrame({
        "Portfolio_Gross": cumulative_index(results["Gross_Return"], start_date),
        "Portfolio_Net": cumulative_index(results["Net_Return"], start_date),
        "Benchmark": cumulative_index(results["Benchmark_Return"], start_date),
    })
    cumulative.index.name = "Date"

    return {**sim, "trades": trades, "turnover": turnover,
            "results": results, "cumulative": cumulative, "cost_bps": cost_bps}


# ============================================================
# PERFORMANCE MEASURES (copied from the notebook, Block 8)
# ============================================================

def drawdown_series(returns):
    wealth = pd.concat([pd.Series([1.0]), (1 + returns).cumprod().reset_index(drop=True)])
    wealth.index = [returns.index[0] - pd.offsets.MonthEnd(1)] + list(returns.index)
    return wealth / wealth.cummax() - 1


def performance_metrics(r, rb, rf, periods=PERIODS_PER_YEAR, nw_lags=NW_LAGS):
    assert r.index.equals(rb.index) and r.index.equals(rf.index), "Dates do not match"

    n = len(r)
    excess = r - rf
    excess_b = rb - rf
    active = r - rb

    # Return and risk
    ann_mean = r.mean() * periods
    cagr = (1 + r).prod() ** (periods / n) - 1
    vol = r.std(ddof=1) * np.sqrt(periods)
    sharpe = excess.mean() / excess.std(ddof=1) * np.sqrt(periods)

    # CAPM regression (alpha, beta)
    X = sm.add_constant(excess_b.values)
    ols = sm.OLS(excess.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    alpha_m, beta = ols.params
    # t-stat is undefined when the fit is perfect (e.g. benchmark against itself)
    perfect_fit = ols.ssr < 1e-20
    alpha_t = np.nan if perfect_fit else ols.tvalues[0]
    alpha_p = np.nan if perfect_fit else ols.pvalues[0]

    # Active risk and information ratio
    te = active.std(ddof=1) * np.sqrt(periods)
    ir = (active.mean() * periods) / te if te > 1e-12 else np.nan

    # Downside measures
    dd = drawdown_series(r)
    rolling_12m = (1 + r).rolling(12).apply(np.prod, raw=True) - 1

    return pd.Series({
        "Annualised average return": ann_mean,
        "CAGR (geometric)": cagr,
        "Annualised volatility": vol,
        "Sharpe ratio": sharpe,
        "Alpha (annualised)": alpha_m * periods,
        "Alpha t-stat (Newey-West)": alpha_t,
        "Alpha p-value": alpha_p,
        "Beta (monthly, not annualised)": beta,
        "R-squared": ols.rsquared,
        "Tracking error (annualised)": te,
        "Information ratio": ir,
        "Maximum drawdown": dd.min(),
        "Worst 12-month return": rolling_12m.min(),
        "Best month": r.max(),
        "Worst month": r.min(),
        "Months": n,
    })


def calendar_returns(r):
    return (1 + r).groupby(r.index.year).prod() - 1


# ============================================================
# APP LOGIC
# ============================================================

def select_sample(returns, rf, start_date, first_year):
    """Keep the months from January of first_year onwards."""
    if first_year <= returns.index[0].year:
        return returns, rf, start_date
    keep = returns.index.year >= first_year
    # The portfolio is formed at the month-end before the first return
    new_start = returns.index[keep][0] - pd.offsets.MonthEnd(1)
    return returns.loc[keep], rf.loc[keep], new_start


def build_backtests(returns, rf, start_date, user_weights, rebalance_month, cost_bps):
    """Backtests of the user portfolio, the proposed strategy and the 70/30 mix."""
    assets = USD_ASSETS + EUR_ASSETS
    benchmark = returns[BENCHMARK]

    def run(columns, weights, month, bps):
        w = pd.Series(weights, dtype=float)[columns]
        return run_backtest(returns[columns], w, month, bps, INCLUDE_INITIAL_COST,
                            benchmark, rf, start_date)

    blend_assets = list(BLEND_WEIGHTS)
    return {
        "user": run(assets, user_weights, rebalance_month, cost_bps),
        "base": run(assets, TARGET_WEIGHTS, REBALANCE_MONTH, COST_BPS_BASE),
        "blend": run(blend_assets, BLEND_WEIGHTS, REBALANCE_MONTH, COST_BPS_BASE),
    }


def metrics_table(series, benchmark, rf):
    table = pd.DataFrame({
        name: performance_metrics(r, benchmark, rf) for name, r in series.items()
    })
    # Not meaningful for the benchmark against itself
    table.loc[["Alpha t-stat (Newey-West)", "Alpha p-value",
               "Tracking error (annualised)", "Information ratio"], "MSCI World"] = np.nan
    return table


PERCENT_ROWS = [
    "Annualised average return", "CAGR (geometric)", "Annualised volatility",
    "Alpha (annualised)", "Tracking error (annualised)", "Maximum drawdown",
    "Worst 12-month return", "Best month", "Worst month",
]


def format_value(row, value):
    if pd.isna(value):
        return "n.a."
    if abs(value) < 5e-9:
        value = 0.0  # avoid "-0.00%" from floating-point noise
    if row in PERCENT_ROWS:
        return f"{value:.2%}"
    if row == "Alpha p-value":
        return f"{value:.3f}"
    if row == "Months":
        return f"{int(value)}"
    return f"{value:.2f}"


def format_table(table):
    return pd.DataFrame(
        {col: [format_value(row, table.loc[row, col]) for row in table.index]
         for col in table.columns},
        index=table.index,
    )


def interpret(own, bench, name):
    """Plain-language reading of every measure, for the chosen portfolio."""
    def compare(row, higher="higher than", lower="lower than"):
        a, b = own[row], bench[row]
        shown = 4 if row != "Sharpe ratio" else 2   # decimals as displayed (percent rows: 2 dp of %)
        if round(a, shown) == round(b, shown):
            return "in line with"
        return higher if a > b else lower

    p = lambda v: f"{v:.2%}"
    significant = pd.notna(own["Alpha p-value"]) and own["Alpha p-value"] < 0.05
    alpha_text = (
        "statistically different from zero at the 5% level" if significant
        else "**not** statistically different from zero at the 5% level, "
             "so it is not evidence of skill"
    )
    ir = own["Information ratio"]
    ir_text = (
        "n.a." if pd.isna(ir) else
        f"{ir:.2f}: the portfolio {'beat' if ir > 0 else 'lagged'} the MSCI World "
        f"on average, with a tracking error of {p(own['Tracking error (annualised)'])}"
    )
    return "\n".join([
        f"**{name}** against the MSCI World, over the selected period:",
        f"- **Return:** {p(own['CAGR (geometric)'])} per year compounded "
        f"(arithmetic average {p(own['Annualised average return'])}), "
        f"{compare('CAGR (geometric)')} the benchmark's {p(bench['CAGR (geometric)'])}.",
        f"- **Volatility:** {p(own['Annualised volatility'])}, "
        f"{compare('Annualised volatility')} the benchmark's "
        f"{p(bench['Annualised volatility'])}. It measures how much returns vary.",
        f"- **Sharpe ratio:** {own['Sharpe ratio']:.2f} "
        f"({compare('Sharpe ratio', 'above', 'below')} {bench['Sharpe ratio']:.2f}). "
        "Excess return earned per unit of total risk.",
        f"- **Beta:** {own['Beta (monthly, not annualised)']:.2f}. For a 1% move in the "
        "benchmark's excess return, the portfolio's moved on average by about "
        f"{own['Beta (monthly, not annualised)']:.2f}%.",
        f"- **Alpha:** {p(own['Alpha (annualised)'])} per year after adjusting for beta, "
        f"{alpha_text}.",
        f"- **Information ratio:** {ir_text}.",
        f"- **Maximum drawdown:** {p(own['Maximum drawdown'])} from a previous peak "
        f"(benchmark {p(bench['Maximum drawdown'])}).",
    ])


# ============================================================
# CHARTS
# ============================================================

COLOURS = {
    "Your portfolio": "#6a4ce2",
    "Proposed strategy": "#257de0",
    "MSCI World": "#f47230",
    "70/30 benchmark": "#00b894",
}
ASSET_COLOURS = ["#257de0", "#00b894", "#f47230", "#6a4ce2", "#ee7fac", "#f2a600"]


def colour_scale(names):
    return alt.Scale(domain=list(names), range=[COLOURS[n] for n in names])


def to_long(frame, value_name):
    return (frame.rename_axis("Date").reset_index()
            .melt("Date", var_name="Series", value_name=value_name))


def line_chart(frame, value_name, value_format, height=360):
    return (
        alt.Chart(to_long(frame, value_name))
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y(f"{value_name}:Q", title=value_name,
                    scale=alt.Scale(zero=False), axis=alt.Axis(format=value_format)),
            color=alt.Color("Series:N", scale=colour_scale(frame.columns),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Series:N",
                     alt.Tooltip(f"{value_name}:Q", format=value_format)],
        )
        .properties(height=height)
    )


def calendar_chart(frame):
    data = (frame.rename_axis("Year").reset_index()
            .melt("Year", var_name="Series", value_name="Return"))
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("Year:O", title=None),
            xOffset=alt.XOffset("Series:N", sort=list(frame.columns)),
            y=alt.Y("Return:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("Series:N", scale=colour_scale(frame.columns),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Year:O", "Series:N", alt.Tooltip("Return:Q", format=".2%")],
        )
        .properties(height=320)
    )


def weights_chart(weights):
    named = weights.rename(columns=ASSET_NAMES)
    order = [ASSET_NAMES[t] for t in TARGET_WEIGHTS]
    data = (named.rename_axis("Date").reset_index()
            .melt("Date", var_name="Asset", value_name="Weight"))
    data["Order"] = data["Asset"].map({a: i for i, a in enumerate(order)})
    return (
        alt.Chart(data)
        .mark_area()
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Weight:Q", stack="zero", title=None,
                    axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Asset:N",
                            scale=alt.Scale(domain=order, range=ASSET_COLOURS),
                            legend=alt.Legend(orient="top", title=None, columns=3)),
            order=alt.Order("Order:Q"),
            tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Asset:N",
                     alt.Tooltip("Weight:Q", format=".1%")],
        )
        .properties(height=340)
    )


# ============================================================
# INTERFACE
# ============================================================

def default_inputs(first_year):
    inputs = {f"w_{t}": int(round(w * 100)) for t, w in TARGET_WEIGHTS.items()}
    inputs.update({"cost_bps": COST_BPS_BASE, "rebalance_month": REBALANCE_MONTH,
                   "first_year": first_year})
    return inputs


def reset_inputs(first_year):
    st.session_state.update(default_inputs(first_year))


def sidebar(first_year, last_year):
    for key, value in default_inputs(first_year).items():
        st.session_state.setdefault(key, value)

    st.sidebar.header("Assumptions")
    st.sidebar.button("Reset to proposed strategy", on_click=reset_inputs,
                      args=(first_year,))

    st.sidebar.subheader("Target weights (%)")
    chosen = {
        t: st.sidebar.number_input(ASSET_NAMES[t], min_value=0, max_value=100,
                                   step=5, key=f"w_{t}")
        for t in TARGET_WEIGHTS
    }
    total = sum(chosen.values())
    st.sidebar.write(f"Total: **{total}%**")

    st.sidebar.subheader("Implementation")
    month = st.sidebar.selectbox(
        "Annual rebalancing at the end of",
        [NO_REBALANCING] + list(range(1, 13)),
        format_func=lambda m: "Never (buy and hold)" if m == 0 else calendar.month_name[m],
        key="rebalance_month",
    )
    cost_bps = st.sidebar.slider("Transaction cost (bps per euro traded)",
                                 0, 100, step=5, key="cost_bps")
    year = st.sidebar.select_slider(
        "First year of the sample",
        options=list(range(first_year, last_year + 1)), key="first_year",
    )
    return chosen, total, month, cost_bps, year


def main():
    st.set_page_config(page_title="Multi-Asset Strategy Backtest", layout="wide")
    st.title("Multi-Asset Strategy: Backtest")
    st.caption("Long-only, six-asset portfolio measured in EUR. Proposed strategy: "
               "rebalanced every year at the end of December, 10 bps transaction cost.")

    try:
        returns, rf, start_date = load_data()
    except Exception as error:
        st.error("Could not load the market data. Please reload the page in a few "
                 f"minutes. Details: {error}")
        st.stop()

    first_year = returns.index[0].year
    last_year = returns.index[-MIN_MONTHS].year
    chosen, total, month, cost_bps, year = sidebar(first_year, last_year)

    if total != 100:
        st.error(f"The weights must add up to 100% (currently {total}%).")
        st.stop()

    returns, rf, start_date = select_sample(returns, rf, start_date, year)
    user_weights = {t: v / 100 for t, v in chosen.items()}
    bt = build_backtests(returns, rf, start_date, user_weights, month, cost_bps)

    changed = (
        any(chosen[t] != int(round(w * 100)) for t, w in TARGET_WEIGHTS.items())
        or month != REBALANCE_MONTH or cost_bps != COST_BPS_BASE
    )
    main_name = "Your portfolio" if changed else "Proposed strategy"

    series = {}
    if changed:
        series["Your portfolio"] = bt["user"]["results"]["Net_Return"]
    series["Proposed strategy"] = bt["base"]["results"]["Net_Return"]
    series["MSCI World"] = returns[BENCHMARK]
    series["70/30 benchmark"] = bt["blend"]["results"]["Net_Return"]
    table = metrics_table(series, returns[BENCHMARK], rf)
    wealth = pd.DataFrame(
        {n: cumulative_index(r, start_date) for n, r in series.items()}
    )

    sample_note = "" if year <= first_year else f", sample from {year}"
    st.write(f"**Sample:** {returns.index[0]:%b %Y} to {returns.index[-1]:%b %Y} "
             f"({len(returns)} monthly returns). Showing: **{main_name}**"
             + (f" (your assumptions{sample_note})." if changed else f" (base case{sample_note})."))

    # Headline numbers, compared with the MSCI World
    own, bench = table[main_name], table["MSCI World"]
    headline = [
        ("CAGR", "CAGR (geometric)", True, "normal"),
        ("Volatility", "Annualised volatility", True, "inverse"),
        ("Sharpe ratio", "Sharpe ratio", False, "normal"),
        ("Maximum drawdown", "Maximum drawdown", True, "normal"),
    ]
    for column, (label, row, is_pct, colour) in zip(st.columns(4), headline):
        diff = own[row] - bench[row]
        diff = round(diff * 100, 2) / 100 if is_pct else round(diff, 2)
        diff = 0.0 if diff == 0 else diff  # avoid "-0.00"
        column.metric(
            label,
            format_value(row, own[row]),
            f"{diff * 100:+.2f} pp vs MSCI World" if is_pct
            else f"{diff:+.2f} vs MSCI World",
            delta_color=colour,
        )

    performance, measures, risk, holdings, method = st.tabs(
        ["Performance", "Measures", "Risk", "Holdings and costs", "Method"]
    )

    with performance:
        st.subheader("Growth of 1 EUR")
        st.altair_chart(line_chart(wealth, "Value", ".2f"), width="stretch")
        st.caption(
            "All series start at 1. The weights, rebalancing and cost in the sidebar apply only "
            "to **Your portfolio**; the proposed strategy and the 70/30 benchmark (70% MSCI World, "
            f"30% German government bonds) always rebalance in December with {COST_BPS_BASE} bps "
            "costs. The first year of the sample applies to every series. All returns are net of "
            "ETF fees; the portfolios are also net of transaction costs."
        )
        st.subheader("Calendar-year returns")
        yearly = pd.DataFrame({n: calendar_returns(r) for n, r in series.items()})
        st.altair_chart(calendar_chart(yearly), width="stretch")
        st.caption("The first and last years of the sample may be partial.")

    with measures:
        st.subheader("Performance measures (net of transaction costs)")
        st.dataframe(format_table(table), width="stretch",
                     height=35 * (len(table) + 1) + 3)
        st.caption("Alpha, beta, tracking error and information ratio are measured "
                   "against the MSCI World. Beta is not annualised.")
        st.markdown(interpret(own, bench, main_name))
        st.download_button(
            "Download the measures (CSV)",
            table.to_csv().encode("utf-8"),
            "performance_measures.csv", "text/csv",
        )

    with risk:
        st.subheader("Drawdown: fall from the previous peak")
        drawdowns = pd.DataFrame({n: drawdown_series(r) for n, r in series.items()})
        st.altair_chart(line_chart(drawdowns, "Drawdown", ".0%"), width="stretch")
        st.markdown(
            "**Main limitations**\n"
            "- Past performance does not guarantee future results.\n"
            "- The assets were chosen with knowledge of their history "
            "(hindsight and survivorship bias).\n"
            "- Real estate exposure is a single company (Prologis): concentration risk.\n"
            "- USD assets carry EUR/USD currency risk.\n"
            "- Taxes and advisory fees are not deducted."
        )

    with holdings:
        user = bt["user"]
        st.subheader("Weights held each month")
        st.altair_chart(weights_chart(user["weights_bop"]), width="stretch")

        turnover = user["turnover"]
        if turnover.empty:
            st.write("No rebalancing: there is no trading after the initial purchase.")
        else:
            left, middle, right = st.columns(3)
            left.metric("Rebalancings", len(turnover))
            middle.metric("Average traded volume", f"{turnover['Traded_Volume'].mean():.2%}")
            right.metric("Average cost per rebalancing",
                         f"{turnover['Transaction_Cost'].mean() * 10_000:.2f} bps")

        st.subheader("Sensitivity to transaction costs")
        rows = {}
        for bps in sorted(set(COST_SCENARIOS_BPS + [cost_bps])):
            cols = USD_ASSETS + EUR_ASSETS
            run = run_backtest(returns[cols], pd.Series(user_weights, dtype=float)[cols], month, bps,
                               INCLUDE_INITIAL_COST, returns[BENCHMARK], rf, start_date)
            net = run["results"]["Net_Return"]
            rows[f"{bps} bps"] = {
                "CAGR": f"{(1 + net).prod() ** (12 / len(net)) - 1:.3%}",
                "Value of 1 EUR at the end": f"{(1 + net).prod():.4f}",
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch")
        if month == NO_REBALANCING:
            st.caption("No rebalancing, so no trades and no transaction costs: all rows are equal.")

        st.download_button(
            "Download the monthly results (CSV)",
            user["results"].to_csv().encode("utf-8"),
            "monthly_results.csv", "text/csv",
        )

    with method:
        st.markdown(
            f"""
- **Prices:** Yahoo Finance (yfinance), adjusted for dividends and splits, month-end.
- **Currency:** USD assets are converted into EUR at the EUR/USD rate.
- **Risk-free rate:** German 10-year government yield (Deutsche Bundesbank),
  value at the end of month t-1, converted to a monthly rate.
- **No look-ahead in the rebalancing:** weights for month t are set at the end of t-1.
- **Transaction costs:** charged on purchases and sales, in the month after each
  rebalancing. The initial purchase is not charged.
- **Alpha and beta:** regression of monthly excess returns on MSCI World excess
  returns ({BENCHMARK}); t-statistics use Newey-West errors with {NW_LAGS} lags.
- **70/30 benchmark:** 70% MSCI World and 30% German government bonds, rebalanced
  every December with {COST_BPS_BASE} bps costs.
- **Full sample:** January 2011 to October 2026. The portfolio is formed at the end of
  December 2010 because Yahoo Finance prices of SXR8.DE in 2010 contain errors (for example
  −20.2% in November 2010, when the S&P 500 in euros rose about 5%); the notebook documents
  this check.
- **Sample choice:** a later first year starts a new portfolio at the target weights.
"""
        )
        st.table(pd.DataFrame({
            "Asset": [ASSET_NAMES[t] for t in TARGET_WEIGHTS],
            "Ticker": list(TARGET_WEIGHTS),
            "Proposed weight": [f"{w:.0%}" for w in TARGET_WEIGHTS.values()],
        }).set_index("Asset"))
        if GITHUB_URL:
            st.markdown(f"[Source code on GitHub]({GITHUB_URL}) · [Live app]({APP_URL})")

    st.caption("Academic project (2270 Financial Modeling). Not investment advice.")


if __name__ == "__main__":
    main()
