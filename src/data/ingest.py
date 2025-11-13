import pandas as pd
import yfinance as yf

def load_prices(tickers, start, end=None):
    """
    Return a DataFrame of Close prices (columns = tickers, index = date).
    Works for one or many tickers.
    """
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        progress=False,
        group_by="column",  # <- important; lets us do raw["Close"]
        auto_adjust=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        # Multiple tickers: pick the 'Close' slice
        close = raw["Close"].copy()
    else:
        # Single ticker: make a consistent one-column frame
        # yfinance returns a single-level DF with 'Close' column
        t = tickers[0] if isinstance(tickers, (list, tuple)) else tickers
        close = raw.rename(columns={"Close": t})[[t]]

    close = close.sort_index().ffill().bfill()
    return close
