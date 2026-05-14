"""Smoke tests for CSV loaders."""

from pathlib import Path

import pandas as pd

from src.data_io import load_news_csv, load_ohlcv_csv

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_load_news_fixture():
    df = load_news_csv(FIXTURES / "sample_news.csv")
    assert len(df) > 0
    assert "headline" in df.columns and "date" in df.columns
    assert "publisher" in df.columns


def test_load_news_nrows():
    df = load_news_csv(FIXTURES / "sample_news.csv", nrows=2)
    assert len(df) == 2


def test_load_ohlcv_fixture():
    df = load_ohlcv_csv(FIXTURES / "sample_stock.csv")
    assert set(["Open", "High", "Low", "Close", "Volume"]).issubset(df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df["Date"])
    assert len(df) >= 50
