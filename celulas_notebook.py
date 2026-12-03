# ===== CELL A: put this at the TOP of the notebook, as a TEXT (markdown) cell =====
"""
# 2270 Financial Modeling - Group <MOODLE GROUP NAME>
Members: Filipe <surname>, Carlota <surname>, Vera <surname>, Diogo <surname>,
João <surname>, Diogo Gil

**Setup:** open in Google Colab and choose *Runtime > Run all*. No files need to be
uploaded: data are downloaded from Yahoo Finance, FRED and the Deutsche Bundesbank.
An internet connection is required. Sample dates are set by START and END.

**Optional app:** <STREAMLIT URL>
**Source code:** <GITHUB URL>
"""

# ===== CELL B: first CODE cell =====
# %pip install -q yfinance statsmodels

# ===== CELL C: LAST code cell (reproduces the app evidence shown in the prospectus) =====
# Set these to exactly what you selected in the app for the screenshot
APP_WEIGHTS = {"SXR8.DE": 0.30, "EXHD.DE": 0.30, "EUNK.DE": 0.15,
               "EUNM.DE": 0.15, "PLD": 0.05, "DBC": 0.05}
APP_REBALANCE_MONTH = 12     # 0 = never rebalance
APP_COST_BPS = 50
APP_FIRST_YEAR = None        # None = full sample, otherwise e.g. 2020

keep = (portfolio_returns.index.year >= (APP_FIRST_YEAR or 0))
app_assets = portfolio_returns.loc[keep]
app_start = app_assets.index[0] - pd.offsets.MonthEnd(1)
app_rb = benchmark_monthly.loc[keep]
app_rf = risk_free_rate.loc[keep]

app_bt = run_backtest(app_assets, pd.Series(APP_WEIGHTS)[app_assets.columns],
                      APP_REBALANCE_MONTH, APP_COST_BPS, INCLUDE_INITIAL_COST,
                      app_rb, app_rf, app_start)

app_table = pd.DataFrame({
    "App scenario": performance_metrics(app_bt["results"]["Net_Return"], app_rb, app_rf),
    "MSCI World": performance_metrics(app_rb, app_rb, app_rf),
})
print(f"APP SCENARIO: month={APP_REBALANCE_MONTH}, cost={APP_COST_BPS} bps, "
      f"first year={APP_FIRST_YEAR}")
display(format_metrics(app_table))
app_bt["cumulative"][["Portfolio_Net", "Benchmark"]].plot(
    figsize=(9, 4), title="App scenario: growth of 1 EUR");
