# Multi-Asset Strategy: Backtest App

Streamlit app for the 2270 Financial Modeling group project (Nova SBE). It backtests our
moderate-risk, six-asset portfolio in EUR and lets the user change the main assumptions to see the
effect on performance against the MSCI World and a 70/30 benchmark.

- **Live app:** https://financial-modeling-nova-sbe.streamlit.app
- **Source code:** this repository (`app.py`)

## Proposed strategy (base case)

| Asset | Ticker | Weight |
|---|---|---|
| US equities (S&P 500) | SXR8.DE | 30% |
| German government bonds (5.5–10.5 years) | EXHD.DE | 30% |
| European equities (MSCI Europe) | EUNK.DE | 15% |
| Emerging-market equities (MSCI EM) | EUNM.DE | 15% |
| Real estate (Prologis) | PLD | 5% |
| Commodities (Invesco DB Commodity Index) | DBC | 5% |

Annual rebalancing at the end of December; transaction cost of 10 bps per euro traded, charged in the
following month. Benchmarks: iShares Core MSCI World (EUNL.DE) and a 70% MSCI World / 30% German
government bonds mix. Sample: January 2011 to October 2026 (monthly returns in EUR).

## What the user can change

| Assumption | Options |
|---|---|
| Target weights | Any long-only weights summing to 100% |
| Rebalancing | Once a year at the end of any month, or never (buy and hold) |
| Transaction cost | 0–100 bps per euro traded |
| Sample | Any first year, keeping at least 36 months |

## What the app shows

Growth of €1 (all series start at 1), calendar-year returns, a table of performance measures
(annualised average return, CAGR, volatility, Sharpe ratio, alpha with Newey–West t-statistic,
beta (not annualised), R², tracking error, information ratio, maximum drawdown) with a plain-language
interpretation, drawdowns, weights held each month, turnover and a transaction-cost sensitivity
table. Results can be downloaded as CSV.

## Consistency with the notebook

The data preparation, backtest, transaction-cost and performance functions are copied from the group
notebook. With the default settings the app reproduces the notebook's base-case numbers, and the
notebook's "APP SCENARIO" cell reproduces the scenario shown in the prospectus.

## Data

Downloaded at run time through APIs and cached for 24 hours: adjusted prices from Yahoo Finance
(`yfinance`) and the German 10-year Bund yield from the Deutsche Bundesbank API, used as the
risk-free rate (value at the end of the previous month). No data files are stored in the repository.
The sample starts in December 2010 because Yahoo Finance prices of SXR8.DE in 2010 contain errors.

## Run locally

Requires Python 3.10 or later.

```bash
git clone https://github.com/DiogoGil2727/Financial-Modeling.git
cd Financial-Modeling
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. If Yahoo Finance temporarily limits requests, reload the page
after a minute.

## Deploy on Streamlit Community Cloud

Sign in at https://share.streamlit.io with GitHub, click **Create app**, choose this repository,
branch `main` and main file `app.py`, then **Deploy**.

## Files

| File | Content |
|---|---|
| `app.py` | Data download, calculations and user interface |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

Academic project; not investment advice. Past performance does not guarantee future results.
