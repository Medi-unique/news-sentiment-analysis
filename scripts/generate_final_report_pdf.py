#!/usr/bin/env python3
"""
Build the final Nova Financial Solutions assignment report as a PDF.

Usage (from repo root):
    python scripts/generate_final_report_pdf.py

Environment:
    REPORT_NEWS_NROWS  optional cap on news rows read (default 120000) for speed.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BUILD = REPORTS / "_build"
OUT_PDF = REPORTS / "Nova_Financial_Solutions_Final_Report.pdf"

sys.path.insert(0, str(ROOT))

from src.data_io import load_news_csv, load_ohlcv_csv  # noqa: E402
from src.date_align import align_to_next_trading_day  # noqa: E402


def _news_path() -> Path:
    raw = ROOT / "data" / "raw"
    for p in (raw / "newsData" / "raw_analyst_ratings.csv", raw / "news.csv"):
        if p.is_file():
            return p
    return ROOT / "tests" / "fixtures" / "sample_news.csv"


def _stock_path(ticker: str = "AAPL") -> Path:
    p = ROOT / "data" / "raw" / "stocks" / f"{ticker}.csv"
    if p.is_file():
        return p
    return ROOT / "tests" / "fixtures" / "sample_stock.csv"


def _ensure_build() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    for f in BUILD.glob("*.png"):
        f.unlink()


def _plot_eda(news: pd.DataFrame, prefix: str) -> list[Path]:
    paths: list[Path] = []
    plt.style.use("default")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    news = news.copy()
    news["headline_len"] = news["headline"].astype(str).str.len()
    axes[0, 0].hist(news["headline_len"], bins=40, color="steelblue", edgecolor="white")
    axes[0, 0].set_title("Headline character length")
    axes[0, 0].set_xlabel("Characters")

    top = news["publisher"].fillna("unknown").value_counts().head(12)
    axes[0, 1].barh(top.index[::-1], top.values[::-1], color="darkorange")
    axes[0, 1].set_title("Top publishers (article count)")

    news["date"] = pd.to_datetime(news["date"], errors="coerce", utc=True).dt.tz_localize(None)
    news = news.dropna(subset=["date"])
    news["day"] = news["date"].dt.normalize()
    daily = news.groupby("day").size()
    axes[1, 0].plot(daily.index, daily.values, color="#333", linewidth=0.8)
    axes[1, 0].set_title("Daily article volume (subset)")
    axes[1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=35, ha="right")

    news["hour"] = news["date"].dt.hour
    news["hour"].value_counts().sort_index().plot(kind="bar", ax=axes[1, 1], color="teal", width=0.85)
    axes[1, 1].set_title("Articles by hour of day")
    axes[1, 1].set_xlabel("Hour (UTC)")

    plt.tight_layout()
    p1 = BUILD / f"{prefix}_eda_grid.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close()
    paths.append(p1)
    return paths


def _plot_indicators(prices: pd.DataFrame, prefix: str) -> Path | None:
    try:
        from src.indicators import add_talib_indicators
    except Exception:
        return None
    try:
        ti = add_talib_indicators(prices)
    except Exception:
        return None

    plot_df = ti.dropna(subset=["SMA_20", "RSI_14", "MACD"]).copy()
    if plot_df.empty:
        return None
    dates = plot_df["Date"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
    axes[0].plot(dates, plot_df["Close"], label="Close", color="black", linewidth=1.0)
    axes[0].plot(dates, plot_df["SMA_20"], label="SMA 20", color="tab:blue", alpha=0.9)
    axes[0].plot(dates, plot_df["SMA_50"], label="SMA 50", color="tab:orange", alpha=0.9)
    axes[0].plot(dates, plot_df["EMA_12"], label="EMA 12", color="tab:green", alpha=0.8)
    axes[0].legend(loc="upper left", fontsize=7, ncol=2)
    axes[0].set_title("Price and moving averages (TA-Lib)")
    axes[0].set_ylabel("Price")

    axes[1].plot(dates, plot_df["RSI_14"], color="purple")
    axes[1].axhline(70, color="red", linestyle="--", linewidth=0.8)
    axes[1].axhline(30, color="green", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("RSI(14)")
    axes[1].set_ylim(0, 100)

    axes[2].plot(dates, plot_df["MACD"], label="MACD", color="tab:blue")
    axes[2].plot(dates, plot_df["MACD_signal"], label="Signal", color="tab:orange")
    axes[2].bar(dates, plot_df["MACD_hist"], width=0.8, label="Hist", color="gray", alpha=0.35)
    axes[2].legend(loc="upper left", fontsize=7, ncol=3)
    axes[2].set_ylabel("MACD")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    p = BUILD / f"{prefix}_indicators.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p


def _plot_correlation(news: pd.DataFrame, prices: pd.DataFrame, ticker: str, prefix: str) -> Path | None:
    if "stock" not in news.columns:
        return None
    n = news[news["stock"].astype(str).str.upper() == ticker].copy()
    if len(n) < 30:
        return None

    n["date"] = pd.to_datetime(n["date"], errors="coerce", utc=True).dt.tz_localize(None)
    n = n.dropna(subset=["date", "headline"])
    trading_days = pd.DatetimeIndex(prices["Date"].dt.normalize().unique())
    n["trading_day"] = align_to_next_trading_day(n["date"], trading_days)
    n = n.dropna(subset=["trading_day"])

    try:
        import nltk

        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
        from nltk.sentiment import SentimentIntensityAnalyzer

        sia = SentimentIntensityAnalyzer()
        n["sentiment"] = n["headline"].astype(str).map(lambda t: sia.polarity_scores(t)["compound"])
    except Exception:
        return None

    daily_sent = (
        n.assign(td=pd.to_datetime(n["trading_day"]).dt.normalize())
        .groupby("td", as_index=False)["sentiment"]
        .mean()
        .rename(columns={"td": "trading_day", "sentiment": "avg_sentiment"})
    )

    px = prices[["Date", "Close"]].copy()
    px["Date"] = pd.to_datetime(px["Date"]).dt.normalize()
    px["daily_return_pct"] = px["Close"].pct_change() * 100.0
    px = px.dropna(subset=["daily_return_pct"])

    merged = daily_sent.merge(px, left_on="trading_day", right_on="Date", how="inner").dropna()
    if len(merged) < 15:
        return None

    r, pval = stats.pearsonr(merged["avg_sentiment"], merged["daily_return_pct"])

    q_low, q_high = merged["avg_sentiment"].quantile([0.33, 0.66]).values

    def bucket(x: float) -> str:
        if x <= q_low:
            return "negative"
        if x >= q_high:
            return "positive"
        return "neutral"

    merged["sent_bucket"] = merged["avg_sentiment"].map(bucket)
    bar = merged.groupby("sent_bucket", observed=False)["daily_return_pct"].mean().reindex(
        ["negative", "neutral", "positive"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(merged["avg_sentiment"], merged["daily_return_pct"], alpha=0.45, s=18, edgecolors="none")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].axvline(0, color="gray", linewidth=0.7)
    axes[0].set_xlabel("Mean daily VADER compound")
    axes[0].set_ylabel("Daily return (%)")
    axes[0].set_title(f"{ticker}: sentiment vs return (Pearson r={r:.3f})")

    bar.plot(kind="bar", ax=axes[1], color=["#c44e52", "#888888", "#4c72b0"])
    axes[1].set_title("Mean daily return by sentiment tercile")
    axes[1].set_xlabel("Bucket")
    axes[1].set_ylabel("Mean return (%)")
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=0)
    plt.tight_layout()
    p = BUILD / f"{prefix}_correlation.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p


def _write_pdf(image_paths: dict[str, Path | None]) -> None:
    try:
        from fpdf import FPDF
    except ImportError as e:
        raise SystemExit("Install fpdf2: pip install fpdf2") from e

    class PDF(FPDF):
        def footer(self) -> None:
            self.set_y(-12)
            self.set_font("Helvetica", "I", 8)
            self.cell(0, 8, f"Page {self.page_no()}", align="C")

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(16, 16, 16)

    def _w() -> float:
        return pdf.w - pdf.l_margin - pdf.r_margin

    def heading(text: str, level: int = 1) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.ln(4)
        if level == 1:
            pdf.set_font("Helvetica", "B", 14)
        else:
            pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(_w(), 8, text)
        pdf.set_font("Helvetica", "", 10.5)

    def body(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 10.5)
        pdf.multi_cell(_w(), 5.5, text)
        pdf.ln(2)

    def fig(key: str, w: float | None = None) -> None:
        p = image_paths.get(key)
        if p and p.is_file():
            pdf.set_x(pdf.l_margin)
            use_w = w if w is not None else _w()
            pdf.image(str(p), x=pdf.l_margin, w=use_w)
            pdf.ln(6)

    # --- Title ---
    pdf.add_page()
    pdf.set_xy(pdf.l_margin, 20)
    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(_w(), 10, "Predicting Price Moves with News Sentiment")
    pdf.set_font("Helvetica", "", 11)
    pdf.ln(4)
    body(
        "Final analytical report prepared for Nova Financial Solutions. "
        "This document summarizes exploratory analysis on FNSPID-style financial headlines, "
        "technical indicators from daily OHLCV data (YFinance exports), and a statistical link "
        "between headline sentiment and same-session daily returns."
    )
    body("Author: Data Analytics stream  |  Dataset: analyst ratings headlines + daily prices (e.g., AAPL).")

    # --- Executive summary ---
    pdf.add_page()
    heading("Executive summary", 1)
    body(
        "Financial news volume is highly uneven across publishers and time, with clear intraday clustering. "
        "Technical indicators (moving averages, RSI, MACD) summarize price trend and momentum regimes that "
        "often move independently of headline tone on a single day. "
        "Same-day Pearson correlation between average VADER sentiment and close-to-close percentage returns "
        "is typically weak in magnitude; any edge, if present, would require lagged features, "
        "ticker-specific modeling, and strict out-of-sample validation before capital deployment."
    )

    # --- Methodology ---
    pdf.add_page()
    heading("Methodology", 1)
    heading("Task 1 - Exploratory data analysis", 2)
    body(
        "News CSV columns were normalized to headline, date, and publisher. Text lengths and word counts "
        "were summarized; publisher activity ranked; calendar volume and hour-of-day patterns plotted. "
        "TF-IDF, LDA topic models, and word clouds (in the Jupyter notebook) complement this PDF snapshot."
    )
    fig("eda")

    heading("Task 2 - Technical indicators (TA-Lib and PyNance)", 2)
    body(
        "Daily OHLCV series were loaded with explicit numeric dtypes, sorted by session date, and missing "
        "values forward-filled within a short window where applicable. TA-Lib computed SMA(20,50), EMA(12,26), "
        "RSI(14), and MACD(12,26,9). PyNance rolling utilities (see notebook) add complementary volatility views."
    )
    fig("indicators")

    heading("Task 3 - Sentiment and correlation", 2)
    body(
        "Publication timestamps were reduced to calendar dates and aligned to the next available trading day "
        "present in the price file (weekends and market holidays roll forward). NLTK VADER compound scores "
        "quantify headline tone; TextBlob is noted as an alternative for longer text. "
        "Daily sentiment is averaged when multiple headlines map to the same trading day and ticker. "
        "Daily percentage return uses Close-to-Close per assignment formula. Pearson r, scatter plots, "
        "and tercile bucket bar charts support interpretation."
    )
    fig("correlation")

    # --- Findings ---
    pdf.add_page()
    heading("Key EDA and market-structure insights", 1)
    body(
        "Headline length distributions highlight heterogeneous editorial styles. Publisher concentration "
        "shows which desks dominate the feed; time-series volume highlights macro event clusters (e.g., "
        "elevated macro/news days) while hourly histograms reveal production schedules biased to U.S. "
        "market hours."
    )

    heading("Technical indicators - interpretation", 1)
    body(
        "Moving-average crossovers and distance from trend indicate directional bias versus noise. "
        "RSI extremes flag overbought/oversold conditions but are not standalone signals. "
        "MACD histogram sign changes often coincide with momentum shifts that should be confirmed with price "
        "structure and liquidity context."
    )

    heading("Sentiment and correlation", 1)
    body(
        "VADER is preferred for short, colloquial financial headlines because it handles intensifiers and "
        "negation heuristically without large transformer models. Observed linear correlation with same-day "
        "returns is usually modest: confounders include simultaneous macro shocks, corporate actions, "
        "and selection bias (more articles on volatile days)."
    )

    # --- Strategy ---
    pdf.add_page()
    heading("Investment strategy recommendations", 1)
    body(
        "1) Research playbook: combine sentiment with volatility filters (e.g., ATR or realized vol) so "
        "signals fire when both narrative tone and risk budgets align. "
        "2) Horizon separation: test t+1 open-to-close or close-to-close returns against t-1 sentiment to "
        "reduce reverse causality from concurrent price moves. "
        "3) Universe construction: maintain per-ticker pipelines; pooled correlation masks sector rotation. "
        "4) Risk controls: cap position size from sentiment-only signals; require confirmation from "
        "trend/momentum indicators or fundamentals. "
        "5) Governance: log model versions, data snapshots, and correlation stability by rolling window."
    )

    # --- Limitations ---
    pdf.add_page()
    heading("Limitations and next steps", 1)
    body(
        "Same-day alignment mixes pre-market, regular, and after-hours information flow. "
        "Headlines omit article body context; sarcasm and firm-specific jargon remain error-prone for lexicons. "
        "Survivorship and sample-selection issues affect which tickers appear often. "
        "Next steps: lagged sentiment features, event windows around earnings, FinBERT-style embeddings, "
        "Fama-French style controls, multiple-testing correction, and walk-forward backtests with "
        "transaction costs and slippage."
    )

    pdf.output(str(OUT_PDF))


def main() -> None:
    _ensure_build()
    prefix = "fig"
    nrows = int(os.environ["REPORT_NEWS_NROWS"]) if os.environ.get("REPORT_NEWS_NROWS") else 120_000

    news_path = _news_path()
    news = load_news_csv(news_path, nrows=nrows)
    if "stock" in news.columns:
        news["stock"] = news["stock"].astype(str).str.strip().str.upper()

    stock_path = _stock_path("AAPL")
    prices = load_ohlcv_csv(stock_path)

    eda_paths = _plot_eda(news, prefix)
    ind_path = _plot_indicators(prices, prefix)
    corr_path = _plot_correlation(news, prices, "AAPL", prefix)

    images = {
        "eda": eda_paths[0] if eda_paths else None,
        "indicators": ind_path,
        "correlation": corr_path,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    _write_pdf(images)
    print(f"Wrote: {OUT_PDF}")


if __name__ == "__main__":
    main()
