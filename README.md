# Financial-Modeling
Financial Modeling Group Project

# 1. IMPORT LIBRARIES
import yfinance as yf
import pandas as pd
import numpy as np


# 2. DEFINE PERIOD AND ASSETS
start_date = "2010-06-1"
end_date = "2026-11-01"
# Assets traded in USD
usd_assets = ["O", "DBC"]
# ETFs traded in EUR on Xetra
eur_assets = ["EUNK.DE", "SXR8.DE", "EUNM.DE"]
# Exchange rate: USD per EUR
fx_ticker = "EURUSD=X"


# 3. DOWNLOAD DAILY ADJUSTED PRICES
tickers = usd_assets + eur_assets + [fx_ticker]
raw_data = yf.download(
    tickers,
    start=start_date,
    end=end_date,
    auto_adjust=True,
    progress=False)
prices_daily = raw_data["Close"]


# 4. CONVERT USD ASSETS INTO EUR
prices_eur = prices_daily.copy()
for ticker in usd_assets:
    prices_eur[ticker] = (prices_daily[ticker] / prices_daily[fx_ticker])
# Remove the exchange rate from the portfolio data
prices_eur = prices_eur.drop(columns=[fx_ticker])


# 5. CONVERT TO MONTH-END PRICES
prices_monthly = prices_eur.resample("ME").last()


# 6. CHECK MISSING VALUES

print("Missing values:")
print(prices_monthly.isnull().sum())
print("\nFirst available observation:")
print(prices_monthly.apply(lambda x: x.first_valid_index()))


# 7. INSPECT THE DATA
print("\nMonthly adjusted prices in EUR:")
display(prices_monthly.head())
print("\nLast observations:")
display(prices_monthly.tail())
