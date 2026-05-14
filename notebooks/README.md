# Notebooks

Run Jupyter from the project root so paths resolve correctly:

```bash
cd news-sentiment-analysis
jupyter lab
```

| File | Task |
|------|------|
| `task1_eda.ipynb` | Task 1 — EDA |
| `task2_indicators.ipynb` | Task 2 — TA-Lib + PyNance |
| `task3_sentiment_correlation.ipynb` | Task 3 — sentiment vs returns |

Paths to `data/raw/` are auto-resolved. For a **quick** Task 1 run on a large news file, set `EDA_MAX_ROWS` (e.g. `50000`) before starting the kernel. For Task 3 CI-style smoke, set `TASK3_USE_FIXTURE=1`.

Execute headless (optional):

```bash
set EDA_MAX_ROWS=50000
set TASK3_USE_FIXTURE=1
jupyter nbconvert --execute --to notebook --output-dir=build --output=task1-run.ipynb notebooks/task1_eda.ipynb
```
