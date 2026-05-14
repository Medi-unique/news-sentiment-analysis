"""Align article timestamps to the next session trading day (NYSE-style calendar from prices)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def align_to_next_trading_day(
    timestamps: pd.Series | pd.DatetimeIndex,
    trading_days: pd.DatetimeIndex | pd.Series,
) -> pd.Series:
    """
    Map each publication time to a **trading session date** in ``trading_days``.

    Publication is first reduced to its **calendar date** (midnight). The assigned
    trading day is the earliest date in ``trading_days`` that is on or after that
    calendar date. Weekend and holiday gaps map to the next session present in
    ``trading_days``.
    """
    ts = pd.to_datetime(pd.Series(timestamps), errors="coerce")
    cal = pd.DatetimeIndex(pd.to_datetime(trading_days, errors="coerce")).normalize()
    cal_np = np.array(cal.unique(), dtype="datetime64[ns]")
    cal_np.sort()

    pub = ts.dt.normalize().to_numpy(dtype="datetime64[ns]")
    pos = np.searchsorted(cal_np, pub, side="left")
    out = np.full(len(pub), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid = pos < len(cal_np)
    out[valid] = cal_np[pos[valid]]
    return pd.Series(pd.to_datetime(out), index=ts.index)
