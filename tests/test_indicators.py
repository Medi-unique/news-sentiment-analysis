"""Tests for TA-Lib indicator wrapper."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("talib")

from src.data_io import load_ohlcv_csv
from src.indicators import add_talib_indicators

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_add_talib_indicators_shapes_and_finite_tail():
    df = load_ohlcv_csv(FIXTURES / "sample_stock.csv")
    out = add_talib_indicators(df)
    assert len(out) == len(df)
    for col in ("SMA_20", "SMA_50", "EMA_12", "EMA_26", "RSI_14", "MACD", "MACD_signal", "MACD_hist"):
        assert col in out.columns
    tail = out.iloc[-10:]
    assert tail["SMA_20"].notna().all()
    assert tail["RSI_14"].notna().any()
    assert not np.isnan(tail["MACD"]).all()
