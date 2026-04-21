# Time Series Forecasting — US Beer, Wine & Liquor Store Sales

Final exam project for the Forecasting course at IESEG School of Management (2026).

The notebook analyses monthly US retail sales for beer, wine, and liquor stores (FRED series `MRTSSM4453USN`) using the full forecasting workflow: exploratory analysis, variance stabilisation, ETS and ARIMA modelling, residual diagnostics, out-of-sample forecasting, and a comparison with machine learning approaches (NNAR, XGBoost).

**Best model:** SARIMA(2,1,2)(1,0,2)[12] — MAPE **2.3%** on a 24-month hold-out test set.

![Training data time plot](outputs/figures/time_plot_training.png)

---

## Dataset

| Field | Detail |
|---|---|
| Source | [FRED — Federal Reserve Bank of St. Louis](https://fred.stlouisfed.org/series/MRTSSM4453USN) |
| Series ID | `MRTSSM4453USN` |
| Description | Monthly US retail sales for beer, wine, and liquor stores (millions of dollars, not seasonally adjusted) |
| Frequency | Monthly |
| Coverage | January 1992 – January 2026 (409 observations) |
| Seasonality | Strong annual cycle with a consistent December peak |

Full metadata and formal citation: [`data/data_description.md`](data/data_description.md).

---

## Repository Structure

```
.
├── data/
│   ├── raw/
│   │   └── MRTSSM4453USN.csv        # Original FRED download — do not modify
│   └── data_description.md          # Dataset metadata and citation
│
├── notebooks/
│   └── final_assignment.ipynb       # Main deliverable
│
├── outputs/
│   └── figures/                     # All plots saved by the notebook (PNG)
│
├── Forecasting_initiate.py          # Course helper: imports, plotting defaults, utility functions
├── .gitignore
└── README.md
```

---

## Analysis Steps

![Seasonal plot](outputs/figures/seasonal_plot.png)

The notebook covers the eight steps required by the assignment:

1. **Train / test split** — last 24 months (Feb 2024 – Jan 2026) held out as the test set
2. **Exploratory analysis** — time plot, seasonal plot, seasonal subseries plot, ACF/PACF
3. **Variance stabilisation** — Box-Cox transformation (optimal λ ≈ −0.16, near-log); applied to ARIMA and ML pipelines
4. **ETS models** — ETS(M,A,M) vs. ETS(M,Ad,M); final model in state-space form with parameter estimates
5. **ARIMA models** — auto-ARIMA vs. manual SARIMA(1,1,1)(1,1,1)[12] from ACF/PACF; final model in backshift notation with parameter estimates
6. **Model comparison** — test-set accuracy (RMSE, MAE, MAPE) and Ljung-Box residual diagnostics
7. **Out-of-sample forecasts** — 24-month horizon with 95% prediction intervals, retrained on the full series
8. **Extra** — NNAR (MLP, 2-hidden-layer) and XGBoost compared against the final classical model

---

## Results

| Model | RMSE | MAE | MAPE (%) |
|-------|------|-----|----------|
| **SARIMA(2,1,2)(1,0,2)[12]** | 174.2 | 139.5 | **2.3** |
| ETS(M,A,M) | 224.9 | 183.5 | 3.0 |
| XGBoost | 292.2 | 235.2 | 3.9 |
| NNAR (MLP) | 1863.5 | 1413.3 | 23.7 |

![Final out-of-sample forecast](outputs/figures/oos_forecast_final.png)

SARIMA outperforms on every metric. Its Ljung-Box test confirms white-noise residuals (p ≈ 1.0 at lags 12 and 24). ETS residuals still contain significant autocorrelation at the same lags, making SARIMA the clear final choice.

---

## Setup

The project uses Python 3.10. Install dependencies with:

```bash
pip install pandas numpy scipy matplotlib seaborn cycler ipython
pip install statsmodels statsforecast pmdarima
pip install fpppy supersmoother tsfeatures
pip install scikit-learn xgboost mlforecast mlflow
conda install -c anaconda unidecode   # conda-only package
```

`Forecasting_initiate.py` will attempt to auto-install any missing packages on first run.

### Run the notebook

```bash
cd notebooks/
jupyter notebook final_assignment.ipynb
```

---

## Citation

> U.S. Census Bureau, *Retail Sales: Beer, Wine, and Liquor Stores* [MRTSSM4453USN], retrieved from FRED, Federal Reserve Bank of St. Louis; https://fred.stlouisfed.org/series/MRTSSM4453USN, April 2026.
