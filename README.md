# News Sentiment Analysis

Professional scaffold for **Task 1** (financial news EDA) and **Task 2** (technical indicators with TA-Lib and PyNance).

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

Place your datasets under `data/raw/` (e.g. news CSV with headline and date columns; OHLCV stock CSV). Filenames are ignored by git by default—use `tests/fixtures/` for small sample files used in CI.

**GitHub:** initialize the remote from this folder so `.github/workflows/` is at the **repository root** (not nested one level deeper), or Actions will not run.

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `notebooks/task1_eda.ipynb` | Descriptive stats, time series, TF-IDF/LDA, publisher analysis |
| `notebooks/task2_indicators.ipynb` | Data prep, SMA/EMA/RSI/MACD, PyNance metrics, charts |

## Branches (course workflow)

1. `task-1` — EDA and initial CI
2. Merge to `main` via PR
3. `task-2` — indicators notebook

## CI

GitHub Actions runs `pytest` on push and pull request. TA-Lib is built from source on the Linux runner (see workflow).

## License

Educational use.
