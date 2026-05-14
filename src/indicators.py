"""Technical indicators via TA-Lib (used by notebooks and tests)."""

from __future__ import annotations

import pandas as pd


def add_talib_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append SMA, EMA, RSI, and MACD columns to an OHLCV frame with a ``Close`` column.
    """
    import talib

    close = df["Close"].astype(float).values
    out = df.copy()
    out["SMA_20"] = talib.SMA(close, timeperiod=20)
    out["SMA_50"] = talib.SMA(close, timeperiod=50)
    out["EMA_12"] = talib.EMA(close, timeperiod=12)
    out["EMA_26"] = talib.EMA(close, timeperiod=26)
    out["RSI_14"] = talib.RSI(close, timeperiod=14)
    macd, signal, hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    out["MACD"] = macd
    out["MACD_signal"] = signal
    out["MACD_hist"] = hist
    return out
