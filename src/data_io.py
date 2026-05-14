"""Load and validate news and OHLCV datasets used by notebooks and tests."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_NEWS_COLUMNS = ("headline", "date", "publisher")
FLEX_NEWS_ALIASES = {
    "headline": ("headline", "title", "text", "article"),
    "date": ("date", "datetime", "published", "time"),
    "publisher": ("publisher", "author", "source", "site"),
}

DEFAULT_OHLCV = ("Open", "High", "Low", "Close", "Volume")


def _normalize_columns(df: pd.DataFrame, mapping: dict[str, Iterable[str]]) -> pd.DataFrame:
    lower = {c.lower(): c for c in df.columns}
    renames: dict[str, str] = {}
    for canonical, options in mapping.items():
        for opt in options:
            key = opt.lower()
            if key in lower:
                renames[lower[key]] = canonical
                break
    return df.rename(columns=renames)


def load_news_csv(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Load a news CSV and normalize headline/date/publisher column names.

    ``nrows`` is passed to ``pandas.read_csv`` for faster smoke tests or partial loads.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"News CSV not found: {p}")
    df = pd.read_csv(p, nrows=nrows)
    df = _normalize_columns(df, FLEX_NEWS_ALIASES)
    missing = [c for c in ("headline", "date") if c not in df.columns]
    if missing:
        raise ValueError(f"News CSV missing required columns after alias map: {missing}. Got: {list(df.columns)}")
    if "publisher" not in df.columns:
        df["publisher"] = "unknown"
    return df


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load stock OHLCV; expects Date index or column plus OHLCV names (case-insensitive)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"OHLCV CSV not found: {p}")
    df = pd.read_csv(p)
    # Normalize column names to Title Case for OHLCV
    col_map = {c: c.strip() for c in df.columns}
    df = df.rename(columns=col_map)
    lower = {c.lower(): c for c in df.columns}
    rename: dict[str, str] = {}
    for want in DEFAULT_OHLCV:
        for variant in (want, want.lower(), want.upper()):
            if variant.lower() in lower:
                rename[lower[variant.lower()]] = want
                break
    df = df.rename(columns=rename)
    # Date column common names
    date_col = None
    for candidate in ("Date", "date", "datetime", "time"):
        if candidate in df.columns:
            date_col = candidate
            break
    if date_col is None and isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index.name = "Date"
        df = df.reset_index()
        date_col = "Date"
    if date_col:
        df["Date"] = pd.to_datetime(df[date_col])
        if date_col != "Date":
            df = df.drop(columns=[date_col])
    else:
        raise ValueError("Could not find a date column or datetime index in OHLCV CSV.")
    for col in DEFAULT_OHLCV:
        if col not in df.columns:
            raise ValueError(f"OHLCV CSV missing column: {col}. Got: {list(df.columns)}")
    df = df.sort_values("Date").reset_index(drop=True)
    for col in DEFAULT_OHLCV:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
