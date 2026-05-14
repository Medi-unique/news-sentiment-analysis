"""Trading-day alignment for news timestamps."""

import pandas as pd

from src.date_align import align_to_next_trading_day


def test_align_weekend_article_to_next_monday():
    # Calendar must extend past the weekend so a following session exists
    trading = pd.bdate_range("2020-03-02", periods=10, freq="C")
    ts = pd.Series([pd.Timestamp("2020-03-07 12:00:00")])  # Saturday
    out = align_to_next_trading_day(ts, trading)
    assert pd.Timestamp(out.iloc[0]).normalize() == pd.Timestamp("2020-03-09").normalize()


def test_align_trading_day_unchanged_when_session_exists():
    trading = pd.bdate_range("2020-03-02", periods=5, freq="C")
    ts = pd.Series([pd.Timestamp("2020-03-03 16:00:00")])  # Tuesday session
    out = align_to_next_trading_day(ts, trading)
    assert pd.Timestamp(out.iloc[0]).normalize() == pd.Timestamp("2020-03-03").normalize()
