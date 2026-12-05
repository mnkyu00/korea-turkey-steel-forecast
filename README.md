# Forecasting Korea → Türkiye Steel Export Prices
**Live dashboard:** https://korea-turkey-steel.streamlit.app
Monthly forecasts of the FOB unit value of Korean cold-rolled and coated steel exported to Türkiye,
built only from public data, with an honest look at how far the forecasts can be trusted.

> Work in progress: pipeline, backtest and dashboard are done; public deployment comes next.

## Results (rolling-origin backtest, 2018–2026, 106 forecasts per horizon)
| | 1 month ahead | 3 months ahead |
|---|---|---|
| Naive error ("same as this month") | USD 42/t | USD 62/t |
| Ridge model error | USD 39/t (−7%) | USD 57/t (−8%) |
| Direction correct | 65% | 66% |
| 80% interval hit rate, calm / shock months | 88% / 63% | 84% / 57% |

The model's edge comes from shock periods (about 13% lower error than naive); in calm months it is close to naive.
Its intervals are reliable in calm months and too narrow in shocks.

## Data
| Source | Series |
|---|---|
| Korea Customs Service (data.go.kr) | Monthly exports to Türkiye by HS code (7208, 7209, 7210, 7225) |
| FRED / IMF | Iron ore, coal, Brent, EU natural gas, KRW/USD |
| Bank of Korea ECOS | Export price indices for steel products |
| CBRT EVDS / TURKSTAT | USD/TRY, domestic producer price index (basic metals, iron & steel) |
| New York Fed | Global Supply Chain Pressure Index |
| Baltic Dry Index | used locally, not redistributed |

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m steelcast.build_dataset
python -m steelcast.backtest        # ~10 min
streamlit run app/streamlit_app.py
```

## AI use
Developed with assistance from Claude and Claude Code. Design decisions, data checks and
interpretation are my own; every step was run and reviewed by me.
