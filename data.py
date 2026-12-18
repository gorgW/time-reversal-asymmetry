"""Daily data: ETF closes from Yahoo Finance (dividend-adjusted) and implied-volatility index closes from Cboe."""
import io
import urllib.request

import numpy as np
import pandas as pd


def yahoo_close(ticker, start, end):
    import yfinance as yf
    s = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)["Close"]
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    return s


def cboe_close(symbol):
    """Full daily history of a Cboe index, e.g. VIX, VXN, RVX, VXD, VXEEM, OVX, GVZ."""
    url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    df = pd.read_csv(io.StringIO(urllib.request.urlopen(req, timeout=30).read().decode()))
    df.columns = [c.strip().upper() for c in df.columns]
    return pd.Series(df["CLOSE"].values, index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"))


def load_pair(etf="SPY", index="VIX", start="1993-01-01", end=None):
    """DataFrame with columns r (daily log return) and v (log index level), on common trading days."""
    stop = str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()) if end else None   # Yahoo's end is exclusive
    px, vol = yahoo_close(etf, start, stop), cboe_close(index)
    df = pd.concat([np.log(px).diff(), np.log(vol[vol > 0])], axis=1, keys=["r", "v"], join="inner").dropna()
    df = df[df.index >= pd.Timestamp(start)]
    return df[df.index <= pd.Timestamp(end)] if end else df
