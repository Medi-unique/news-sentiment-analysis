# News Sentiment Analysis

Professional scaffold for **Task 1** (financial news EDA) and **Task 2** (technical indicators with TA-Lib and PyNance).

## Setup

```bash
cd news-sentiment-analysis
python -m venv venv
# Windows: venv\Scripts\activate
# Unix: source venv/bin/activate
pip install -r requirements.txt
```

Place your datasets under `data/raw/` (e.g. news CSV with headline and date columns; OHLCV stock CSV). Filenames are ignored by git by default—use `tests/fixtures/` for small sample files used in CI.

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
