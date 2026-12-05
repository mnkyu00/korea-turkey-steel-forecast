# Korea -> Turkiye steel price forecast

## Goal
Forecast the monthly FOB unit value (USD/t) of Korean cold-rolled + coated steel
exports to Turkiye, 1 and 3 months ahead, from public data only.
Show how far the forecasts can be trusted.

## Current state
- Data: `data/raw/` (+ `data/raw_private/bdi_monthly.csv`, not committed).
- Panel: `python -m steelcast.build_dataset` -> `data/processed/panel.csv` (202 months x 49 cols).
- EDA: `notebooks/01_eda.ipynb` (findings table at the end drives model design).
- `data/processed/panel.csv` (has BDI) is gitignored; `panel_public.csv` (no BDI) is committed.
- Target fixed 2026-11-30: A = non-alloy CR (7209) + Zn/Al-coated (7210.30/41/49/61/69).
- Models + backtest done: `python -m steelcast.backtest` (~10 min) -> `reports/backtest_results.csv`,
  `reports/backtest_summary.csv`; analysis in `notebooks/02_models.ipynb`.
- Chosen model: Ridge, core drivers, training from 2010 (`scenarios.CHOSEN`).
  RelMAE vs naive 0.93 (h=1), 0.92 (h=3); gains come from shock periods; 80% intervals
  under-cover in shocks (~60%).
- Dashboard done: `streamlit run app/streamlit_app.py` (tabs: Overview, Forecast, How far to trust,
  Shock Lab, About). Reads `data/processed/panel_public.csv` + `reports/backtest_results.csv` only.
  Streamlit Cloud deps: `app/requirements.txt`.
- Next (12/3-12/5): git init + public GitHub repo, Streamlit Community Cloud deploy, README results.

## Hard rules
- Public data only. Never add company names, internal prices or customer info anywhere
  (code, comments, commit messages, README).
- Never commit `.env` or `data/raw_private/`.
- Do not change the target definition (`config.yaml: targets`) without asking me.
- No look-ahead: features for horizon h must be lagged >= h months; all preprocessing
  is fitted inside each training window.
- Turkish PPI must be used in USD terms (`*_usd` columns), never in lira.

## Commands
- `pip install -r requirements.txt`  (Python 3.11+, in `.venv`)
- `export PYTHONPATH=src` (Windows: `set PYTHONPATH=src`)
- `python -m steelcast.build_dataset`
- `python -m steelcast.backtest`
- `streamlit run app/streamlit_app.py`
- `pytest -q ; ruff check .`

## Conventions
- src layout, type hints, small functions, code comments and docstrings in English.
- After each change, explain it to me in Korean in 3-5 lines, including any
  statistics concept used.
