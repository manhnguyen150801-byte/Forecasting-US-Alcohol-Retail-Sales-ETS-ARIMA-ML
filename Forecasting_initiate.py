"""
Forecasting initiation utilities

This file centralises imports, dependency checks and small helper functions used
across the FLAB notebooks. It is organised into sections with headings so it's
easy to scan and reuse.
"""

#############################
# 1) Dependency check + install
#############################
import sys, subprocess, importlib

# Mapping of top-level module name -> pip package name (when different)
# Add modules used elsewhere in this file. Local/project modules should be set
# to None since they are not pip-installable.
required = {
  'numpy': 'numpy',
  'pandas': 'pandas',
  'seaborn': 'seaborn',
  'matplotlib': 'matplotlib',
  'cycler': 'cycler',
  'fpppy': 'fpppy',
  'scipy': 'scipy',
  'statsmodels': 'statsmodels',
  'tsfeatures': 'tsfeatures',
  'statsforecast': 'statsforecast',
  'sklearn': 'scikit-learn',
  'IPython': 'ipython',
  'mlforecast': 'mlforecast',
  'supersmoother': 'supersmoother',
  'neuralforecast': 'neuralforecast',
  'ray': 'ray[tune]',
  'mlflow': 'mlflow',        # ← ADDED\n",
  'xgboost': 'xgboost',     # ← ADDED\n",
  'pmdarima': 'pmdarima',   # ← ADDED\n",
  'coreforecast': 'coreforecast',   # ← changed from None
  'utilsforecast': 'utilsforecast', # ← changed from None
  # stdlib modules (no install needed)
  'warnings': None, 'os': None, 'random': None, 'calendar': None
}
for mod, pkg in required.items():
  try:
    importlib.import_module(mod)
  except Exception as e:
    if pkg is None:
      print(f"{mod}: missing (likely stdlib or local). Please install or add to PYTHONPATH if needed: {e}")
      continue
    print(f"{mod}: not installed — attempting to install package '{pkg}' via pip")
    try:
      subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', pkg])
      importlib.invalidate_caches()
      importlib.import_module(mod)
      print(f'{mod}: installed and import OK')
    except Exception as ie:
      print(f"Failed to install or import {pkg}: {ie}")


#############################
# 2) Imports & global settings
#############################
import warnings
warnings.filterwarnings(
  "ignore",
  category=UserWarning,
  message=".*FigureCanvasAgg is non-interactive.*"
)
import os
os.environ["NIXTLA_ID_AS_COL"] = "true"

import numpy as np
import random
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from cycler import cycler

# Display / notebook helpers
from IPython.display import display, Markdown, Image

# plotting defaults
np.set_printoptions(suppress=True)
np.random.seed(1)
random.seed(1)
pd.set_option("max_colwidth", 100)
pd.set_option("display.precision", 3)

sns.set_style("whitegrid")
plt.style.use("ggplot")
plt.rcParams.update({
  "figure.figsize": (8, 5),
  "figure.dpi": 100,
  "savefig.dpi": 300,
  "figure.constrained_layout.use": True,
  "axes.titlesize": 12,
  "axes.labelsize": 10,
  "xtick.labelsize": 9,
  "ytick.labelsize": 9,
  "legend.fontsize": 9,
  "legend.title_fontsize": 10,
})



#############################
# 3) Scientific / stats / ML imports
#############################
from fpppy.utils import plot_series
from fpppy.models import LinearRegression

import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.stats.diagnostic import acorr_ljungbox

try:
  from supersmoother import SuperSmoother
except Exception:
  SuperSmoother = None

from scipy import stats
from scipy.stats import pearsonr
from scipy.interpolate import interp1d

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

from statsforecast import StatsForecast
from statsforecast.models import (
  AutoETS,
  WindowAverage,
  Naive,
  SeasonalNaive,
  RandomWalkWithDrift,
  HistoricAverage,
)
from statsforecast.models import SklearnModel
from statsforecast.utils import ConformalIntervals

from mlforecast import MLForecast
from mlforecast.utils import PredictionIntervals

from matplotlib.ticker import MaxNLocator

# Local/project imports (may not be on PyPI)
try:
  from coreforecast.scalers import boxcox, boxcox_lambda
except Exception:
  boxcox = boxcox_lambda = None

from utilsforecast.plotting import plot_series as plot_series_utils
from utilsforecast.evaluation import evaluate
from utilsforecast.feature_engineering import pipeline, trend, fourier
from utilsforecast.losses import rmse, mae, mape as _mape, mase, quantile_loss, mqloss

from itertools import combinations
from functools import partial
from typing import Optional


#############################
# 4) Small helpers and metrics
#############################
def mape(df, models, id_col = "unique_id", target_col = "y"):
  df_mape = _mape(df, models, id_col=id_col, target_col=target_col)
  df_mape.loc[:, df_mape.select_dtypes(include='number').columns] *= 100
  return df_mape


#############################
# 5) Data preparation helper
#############################
from pandas.api import types as pdtypes

def prepare_series(df, date_col, y_col, id_value='Series 1', regressors=[]):
  """
  Prepare a dataframe for forecasting exercises.
  Returns a dataframe with columns: `unique_id`, `ds`, `y` (and any regressors).
  - If `ds` is integer-like and values >= 1800, treat as year and convert to Jan 1 of year.
  - If `ds` is integer-like and max < 1000, keep as-is (likely an ID/index).
  - Otherwise attempt pd.to_datetime(..., errors='raise').
  """
  # Validate columns
  if date_col not in df.columns:
    raise ValueError(f"Date column '{date_col}' not found. Available columns: {list(df.columns)}")
  if y_col not in df.columns:
    raise ValueError(f"Y column '{y_col}' not found. Available columns: {list(df.columns)}")
  for reg in regressors:
    if reg not in df.columns:
      raise ValueError(f"Regressor column '{reg}' not found. Available columns: {list(df.columns)}")

  df_out = df.copy()
  df_out = df_out.rename(columns={date_col: 'ds', y_col: 'y'})
  ds_series = df_out['ds']
  output_cols = ['unique_id', 'ds', 'y', *regressors]

  if pdtypes.is_numeric_dtype(ds_series):
    non_na = ds_series.dropna()
    if len(non_na) > 0:
      as_float = non_na.astype(float)
      all_int_like = np.allclose(as_float, np.round(as_float))
      if all_int_like:
        max_val = float(as_float.max())
        min_val = float(as_float.min())
        if max_val < 1000:
          print(f"Column '{date_col}' appears to contain only small integers (<1000). Keeping as-is.")
          df_out['unique_id'] = id_value
          return df_out[output_cols]
        elif min_val >= 1800:
          print(f"Column '{date_col}' appears to contain year numbers (>=1800). Converting to Jan 1 of each year.")
          try:
            df_out['ds'] = pd.to_datetime(df_out['ds'].astype(int).astype(str) + '-01-01', errors='raise')
          except Exception as e:
            raise ValueError(f"Failed to convert integer-year column '{date_col}' to datetime: {e}")
          df_out['unique_id'] = id_value
          return df_out[output_cols]

  # Try standard conversion first
  try:
    df_out['ds'] = pd.to_datetime(df_out['ds'], errors='raise')
  except Exception:
    try:
      print(f"Standard datetime conversion failed. Trying month-year format (e.g., 'Jan-97')...")
      df_out['ds'] = pd.to_datetime(df_out['ds'], format='%b-%y', errors='raise')
    except Exception:
      try:
        print(f"Trying day-first dot-separated format (e.g., '13.01.2009 00:00:00')...")
        df_out['ds'] = pd.to_datetime(df_out['ds'], format='%d.%m.%Y %H:%M:%S', errors='raise')
      except Exception as e3:
        try:
          print(f"Trying mixed format inference with dayfirst=True...")
          df_out['ds'] = pd.to_datetime(df_out['ds'], format='mixed', dayfirst=True, errors='raise')
        except Exception as e4:
          raise ValueError(f"Failed to convert column '{date_col}' to datetime: {e4}")

  df_out['unique_id'] = id_value
  return df_out[output_cols]

#############################
# 6) Residuals / diagnostic plots
#############################
def plot_diagnostics_series(data):
  fig = plt.figure(figsize=(8, 5))
  ax1 = fig.add_subplot(2, 2, (1, 2))
  ax1.plot(data['ds'], data["resid"]) 
  ax1.set_title("Innovation Residuals")
  ax2 = fig.add_subplot(2, 2, 3)
  plot_acf(data["resid"].dropna(), ax=ax2, zero=False,
       bartlett_confint=False, auto_ylims=True)
  ax2.set_title("ACF Plot")
  ax2.set_xlabel('lag[1]')
  ax3 = fig.add_subplot(2, 2, 4)
  ax3.hist(data["resid"], bins=20)
  ax3.set_title("Histogram")
  ax3.set_xlabel(".resid")
  ax3.set_ylabel("Count")
  plt.tight_layout()
  plt.show()

def plot_diagnostics_forecaster(
  forecaster,
  model: Optional[str] = None,
  n_lags: int = None,
  target_col: str = "y",
  id_col: str = "unique_id",
  time_col: str = "ds",
):
  if model is None:
    model = list(forecaster.models.keys())[0]
  fitted_values = forecaster.forecast_fitted_values()
  insample_forecasts = fitted_values[model]
  residuals = fitted_values[target_col] - insample_forecasts
  fig = plt.figure()
  ax1 = fig.add_subplot(2, 2, (1, 2))
  ax1.plot(fitted_values[time_col], residuals, marker="o")
  ax1.set_title("Residuals")
  ax1.set_ylabel("Residuals")
  ax2 = fig.add_subplot(2, 2, 3)
  plot_acf(
    residuals.dropna(), ax=ax2, zero=False, lags=n_lags,
    bartlett_confint=False, auto_ylims=True
  )
  ax2.set_xlabel("lag [1Q]")
  ax2.set_ylabel("ACF")
  ax3 = fig.add_subplot(2, 2, 4)
  ax3.hist(residuals, bins=20)
  ax3.set_title("Histogram")
  ax3.set_xlabel("Residuals")
  ax3.set_ylabel("Frequency")
  plt.show()

def plot_diagnostics(obj, *args, **kwargs):
  """Convenience wrapper: accepts either a DataFrame (with 'resid') or a forecaster object."""
  if hasattr(obj, 'forecast_fitted_values'):
    return plot_diagnostics_forecaster(obj, *args, **kwargs)
  else:
    return plot_diagnostics_series(obj)


#############################
# 7) Additional helpers / scoring
#############################
def adj_r2_score(y, y_hat, T, k):
  r2 = r2_score(y, y_hat)
  adj_r2 = 1 - (1 - r2) * (T - 1) / (T - k - 1)
  return adj_r2

def aic_score(y, y_hat, T, k):
  sse = np.sum((y - y_hat) ** 2)
  aic = T * np.log(sse / T) + 2 * (k + 2)
  return aic

def aicc_score(y, y_hat, T, k):
  aic = aic_score(y, y_hat, T, k)
  aicc = aic + (2 * (k + 2) * (k + 3)) / (T - k - 3)
  return aicc

def bic_score(y, y_hat, T, k):
  sse = np.sum((y - y_hat) ** 2)
  bic = T * np.log(sse / T) + (k + 2) * np.log(T)
  return bic

def cv_score(mf, df, model, target_col, n_windows, h):
  cv_predictions = mf.cross_validation(
    df, fitted=True, n_windows=n_windows, h=h, static_features=[]
  )
  cv_score = np.mean(
    np.sum((cv_predictions[target_col] - cv_predictions[model]) ** 2, axis=1)
  )
  return cv_score


#############################
# 8) Time series cleaning / smoothing
#############################
def tsclean(series, seasonal_period=None, robust_stl=True):
    """
    Smooth a time series using:
    - `supsmu` (SuperSmoother) for non-seasonal data.
    - `STL` decomposition for seasonal data.
    - Linear interpolation for missing values/outliers.

    Parameters:
    -----------
    series : pd.Series or array-like
        Input time series (may contain NaNs/outliers).
    seasonal_period : int, optional
        If provided, use STL; else use SuperSmoother.
    robust_stl : bool, default=True
        Use robust STL decomposition (resistant to outliers).

    Returns:
    --------
    pd.Series
        Smoothed and interpolated series.
    """
    # Convert to pandas Series if needed
    y = pd.Series(series).copy()
    n = len(y)
    
    # --- Step 1: Handle Missing Values (Linear Interpolation) ---
    if y.isna().any():
        y_interp = y.interpolate(method='linear')  # Fill NaNs linearly
    else:
        y_interp = y.copy()
    
    # --- Step 2: Smoothing (Seasonal vs. Non-Seasonal) ---
    if seasonal_period is not None and n > 2 * seasonal_period:
        # Seasonal: STL Decomposition (+ robust smoothing)
        stl = STL(
            y_interp,
            period=seasonal_period,
            robust=robust_stl
        ).fit()
        smoothed = stl.trend + stl.seasonal  # Reconstruct smoothed series
    else:
        # Non-Seasonal: SuperSmoother (supsmu)
        x = np.arange(n)
        smoother = SuperSmoother().fit(x, y_interp)
        smoothed = pd.Series(smoother.predict(x), index=y.index)
    
    # --- Step 3: Re-Interpolate if Outliers Detected ---
    residuals = y_interp - smoothed
    outlier_threshold = 3 * residuals.std()
    outliers = np.abs(residuals) > outlier_threshold
    
    if outliers.any():
        # Replace outliers via linear interpolation
        y_clean = y_interp.copy()
        y_clean[outliers] = np.nan
        y_final = y_clean.interpolate(method='linear')
    else:
        y_final = y_interp
    
    return y_final

from IPython.display import Image
from typing import Optional
from utilsforecast.losses import rmse, mae, smape
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import kpss
from statsforecast.models import AutoETS
from statsforecast.arima import ndiffs, nsdiffs
from statsforecast.models import ARIMA
from statsforecast.arima import ARIMASummary
from copy import deepcopy
from statsforecast.models import AutoARIMA
import statsmodels.api as sm
from IPython.display import Image

# Fix for AttributeError: module 'pytorch_lightning.utilities' has no attribute 'distributed'
# in older versions of neuralforecast
# try:
#     import pytorch_lightning as pl
#     if not hasattr(pl.utilities, 'distributed'):
#         from types import SimpleNamespace
#         pl.utilities.distributed = SimpleNamespace(log=SimpleNamespace(setLevel=lambda x: None))
# except ImportError:
#     pass

# from neuralforecast import NeuralForecast
# from neuralforecast.models import MLP, NHITS, BiTCN, RNN
# from neuralforecast.losses.pytorch import DistributionLoss, MSE
# from neuralforecast.utils import AirPassengersPanel, AirPassengersStatic
# from neuralforecast.auto import AutoNHITS
# from ray import tune
# import mlflow
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor


#############################
# 9) Set colors of the graphs
#############################

mpl.rcParams['axes.prop_cycle'] = cycler(color=["#000000", "#000000"])
from fpppy.utils import plot_series
mpl.colormaps.register(
    mpl.colors.ListedColormap(
        ["#000000", "#2f2fff"], name="black_and_blue"),
    force=True,
)
mpl.colormaps.register(
    mpl.colors.ListedColormap(
        ["#000000", "#D55E00"], name="black_and_orange"),
    force=True,
)
mpl.colormaps.register(
    mpl.colors.ListedColormap(
        ["#000000", "#000000"], name="black"),
    force=True,
)
mpl.colormaps.register(
    mpl.colors.ListedColormap(
        ["#000000", "#569CC6", "#D55F03"],
        name='black_and_2color',
    ),
    force=True
)
mpl.colormaps.register(
    mpl.colors.ListedColormap(
        ["#000000", "#D55F03", "#569CC6", "#13A076"],
        name='black_and_3color',
    ),
    force=True
)
mpl.colormaps.register(
    mpl.colors.ListedColormap(
        ["#000000", "#D55F03", "#569CC6", "#13A076", "#CC79A7"],
        name='black_and_4color',
    ),
    force=True
)
mpl.colormaps.register(
    mpl.colors.ListedColormap(
        ["#D55F03", "#569CC6", "#13A076", "#CC79A7"],
        name='r_colors',
    ),
    force=True
)