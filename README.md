# News Sentiment Analysis

Professional scaffold for **Tasks 1–3**: EDA, technical indicators, and sentiment–return correlation.

## Setup

```bash
cd news-sentiment-analysis
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### TA-Lib on Windows

The `TA-Lib` Python package needs the [TA-Lib C library](https://github.com/TA-Lib/ta-lib-python#windows) (or a matching binary wheel) before `pip install TA-Lib` succeeds. On Linux/macOS, install the system `ta-lib` development headers, then pip. **CI** (Ubuntu) compiles the C library from source in `.github/workflows/unittests.yml`.

**GitHub:** initialize the remote from this folder so `.github/workflows/` is at the **repository root** (not nested one level deeper), or Actions will not run.

## Data layout

| Path | Use |
|------|-----|
| `data/raw/newsData/raw_analyst_ratings.csv` | News / headlines (large file; gitignored—keep locally) |
| `data/raw/stocks/*.csv` | yfinance OHLCV exports (AAPL, AMZN, GOOG, META, NVDA) |
| `tests/fixtures/*.csv` | Small samples for CI and offline notebook smoke tests |

Top-level `data/raw/*.csv` is gitignored; stock files under `data/raw/stocks/` can be committed. **`__MACOSX`** and `._*` files from macOS zip extraction were removed—do not re-add them.

## Final report (PDF)

The assignment-style write-up (executive summary, methodology, figures, strategy, limitations) is generated to:

`reports/Nova_Financial_Solutions_Final_Report.pdf`

```bash
python scripts/generate_final_report_pdf.py
```

Optional: `set REPORT_NEWS_NROWS=50000` (Windows) or `export REPORT_NEWS_NROWS=50000` to cap rows read from the analyst ratings file for a quicker rebuild.

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `notebooks/task1_eda.ipynb` | Descriptive stats, time series, TF-IDF/LDA, publisher analysis |
| `notebooks/task2_indicators.ipynb` | Data prep, SMA/EMA/RSI/MACD, PyNance metrics, charts |
| `notebooks/task3_sentiment_correlation.ipynb` | Trading-day alignment, VADER sentiment, returns, correlation & plots |

Optional: set `EDA_MAX_ROWS` when executing Task 1 on huge CSVs; for Task 3 use `TASK3_USE_FIXTURE=1` or `TASK3_MAX_ROWS` (see notebook intro).

## Branches (course workflow)

1. `task-1` — EDA and initial CI  
2. Merge to `main` via PR  
3. `task-2` — indicators notebook  
4. Merge to `main` via PR  
5. `task-3` — sentiment vs returns correlation

## CI

GitHub Actions runs `pytest` on push and pull request. TA-Lib is built from source on the Linux runner (see workflow).

## License

Educational use.
