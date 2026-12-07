# Energy Consumption Forecasting System

Machine-learning forecasting of household appliance energy use (next 10 minutes) on the UCI
*Appliances Energy Prediction* dataset. FML mini-project — Rishab Y Sanil, Chinmay G Shet.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py          # trained models and outputs are already included
python -m src.train           # optional: retrain everything (~15-20 min on 1 CPU core)
python -m src.train --fast    # optional: small search budget for a smoke test
```
`data/energydata_complete.csv` is the original UCI file (19,735 rows x 29 columns, 10-min sampling).
Original source: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

## Pipeline (matches the synopsis flowchart)
| Step | Code |
|---|---|
| Data understanding (shape, dtypes, missing, duplicates) | `src/data.py` |
| EDA (distribution, hourly/daily/weekly, temp/humidity vs energy, correlation) | `src/eda.py`, app "EDA" page |
| Preprocessing (datetime index, duplicates, missing, outlier analysis) | `src/data.py` |
| Feature engineering (hour, day, weekday, month, weekend, lags, rolling mean/std) | `src/features.py` |
| Chronological split (first 80% train / last 20% test) | `src/features.py` |
| Models: Linear, Decision Tree, Random Forest, Gradient Boosting, XGBoost | `src/train.py` |
| Tuning: Grid/Random search with `TimeSeriesSplit` | `src/train.py` |
| Evaluation: MAE, RMSE, R2 + naive persistence benchmark | `src/train.py` |
| Explainability: feature, permutation importance, SHAP | `src/explain.py` |
| Streamlit app (Home, EDA, Forecast, Comparison, Explainability, About) | `app.py` |

## Key design decisions
* **No leakage.** Features at time *t* use only data up to *t*; the target is consumption at *t*+10 min.
* **Model selection by cross-validation**, not by test score; the test set is scored once.
* **Outliers kept.** Spikes are real usage events; removing them would flatter the test metrics.
* **`rv1`/`rv2` dropped** (random-noise columns added by the dataset authors).
* **Two feature sets are reported.** `full` = every engineered feature (as in the synopsis);
  `robust` = target lags/rolling stats + time-of-day/week + lights. The ablation
  (`outputs/ablation.csv`, Model Comparison page) shows that adding raw indoor/outdoor sensor readings and
  month/day makes models generalise *worse* to the held-out period (sensor levels drift between the
  training months and the test month; month/day take unseen values). Report this honestly: it means
  environmental variables, one of the synopsis' motivations, add little *beyond* recent consumption here.

## Results (chronological test set, 30 Apr - 27 May 2016)
See `outputs/model_results.csv` for the full table. Highlights: the naive persistence forecast
scores RMSE 65.2 / R2 0.449; the best models (robust features) reach RMSE about 56.4-56.6 / R2 about 0.585,
a modest but real gain. With the full feature set the models are no better than Linear Regression (RMSE about 59-63).
Re-run `python -m src.train` and check `outputs/train.log` for the exact numbers of your run.

## Limitations
One house, ~4.5 months, one test month. Forecasts are one step ahead (10 min) and lag sharp spikes by
about one step. R2 around 0.55-0.6 is typical for this noisy dataset, not a sign of a bug.
