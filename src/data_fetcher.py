# ============================================================
# TASK 1: DATA FETCHER
# Downloads historical stock price data from Yahoo Finance
# ============================================================

import yfinance as yf
import pandas as pd
from datetime import date, timedelta


def fetch_stock_data(ticker: str, prediction_date: str, lookback_days: int = 365) -> pd.DataFrame:
    """
    Downloads historical stock data for a given ticker.

    Args:
        ticker        : NSE symbol e.g. "RELIANCE.NS"
        prediction_date: Target date in "YYYY-MM-DD" format
        lookback_days : How many past days of data to fetch (default 365)

    Returns:
        A clean DataFrame with columns:
        date, open, high, low, close, adj_close, volume
    """
    end_date   = pd.to_datetime(prediction_date) - timedelta(days=1)
    start_date = end_date - timedelta(days=lookback_days)

    # Download from Yahoo Finance
    raw = yf.download(ticker, start=start_date, end=end_date, progress=False)

    if raw.empty:
        raise ValueError(f"No data found for '{ticker}'. Check the symbol and date range.")

    # Flatten MultiIndex columns if present (yfinance sometimes returns them)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    # Rename columns to lowercase snake_case
    raw = raw.rename(columns={
        "Open":      "open",
        "High":      "high",
        "Low":       "low",
        "Close":     "close",
        "Adj Close": "adj_close",
        "Volume":    "volume",
    })

    # If "adj_close" is missing, copy from "close"
    if "adj_close" not in raw.columns:
        raw["adj_close"] = raw["close"]

    # Reset index so "Date" becomes a regular column
    raw = raw.reset_index().rename(columns={"Date": "date"})

    # Drop rows where the price is missing
    raw = raw.dropna(subset=["close", "adj_close"])

    # Sort by date (oldest first)
    raw = raw.sort_values("date").reset_index(drop=True)

    if len(raw) < 50:
        raise ValueError(
            f"Only {len(raw)} rows found for '{ticker}'. Need at least 50. "
            "Try increasing lookback_days."
        )

    return raw


def get_current_price(ticker: str) -> float:
    """Returns the most recent closing price for a ticker."""
    data = yf.download(ticker, period="5d", progress=False)
    if data.empty:
        raise ValueError(f"Could not fetch price for '{ticker}'.")
    return float(data["Close"].iloc[-1])


# ── List of popular Indian stocks ──────────────────────────────────────────
INDIAN_STOCKS = {
    "Reliance Industries":      "RELIANCE.NS",
    "Tata Consultancy Services": "TCS.NS",
    "Infosys":                  "INFY.NS",
    "HDFC Bank":                "HDFCBANK.NS",
    "ICICI Bank":               "ICICIBANK.NS",
    "State Bank of India":      "SBIN.NS",
    "Bharti Airtel":            "BHARTIARTL.NS",
    "ITC":                      "ITC.NS",
    "Kotak Mahindra Bank":      "KOTAKBANK.NS",
    "Hindustan Unilever":       "HINDUNILVR.NS",
    "Larsen & Toubro":          "LT.NS",
    "Asian Paints":             "ASIANPAINT.NS",
    "Maruti Suzuki":            "MARUTI.NS",
    "Titan Company":            "TITAN.NS",
    "Wipro":                    "WIPRO.NS",
    "Bajaj Finance":            "BAJFINANCE.NS",
    "Axis Bank":                "AXISBANK.NS",
}
