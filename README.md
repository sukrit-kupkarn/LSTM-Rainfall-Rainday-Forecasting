# LSTM Rainfall/Rainday Forecasting Model

A time series forecasting project that predicts monthly **rainfall amount (RAINFALL)**
and **number of rainy days (RAINDAY)** for provinces in northern/western Thailand,
comparing a classical **SARIMA** model against a **univariate LSTM**, with an
interactive **Gradio** demo for multi-month forecasts.

## Overview

- Per-province monthly aggregation of RAINFALL and RAINDAY from raw station-level data
- Data cleaning: median imputation per province (with country-wide fallback) and
  Winsorization (1%-99%) per province to handle outliers
- Provinces with less than 36 months of history (e.g. Phitsanulok) are excluded from
  modeling - not enough data for a 12-month seasonal lag
- **SARIMA** (order=(1,1,1), seasonal_order=(1,1,1,12)) and a 2-layer **LSTM**
  (50 units, Dropout 0.2, EarlyStopping) trained separately per province per target
- Evaluated with **one-step-ahead rolling forecast** on the last 20% of each
  province's data using MAE, RMSE, R², and MAPE
- Both models perform comparably overall (average R² ~0.64), with no clear
  overall winner between SARIMA and LSTM
- Interactive Gradio demo loads the saved LSTM models and produces **recursive**
  multi-month forecasts (errors accumulate the further ahead you forecast)

## Tech Stack

- Python, Jupyter Notebook
- TensorFlow / Keras (LSTM)
- statsmodels (SARIMAX)
- scikit-learn (MinMaxScaler, regression metrics)
- pandas, NumPy, matplotlib, seaborn, scipy
- Gradio (interactive demo)

## Project Structure

```
LSTM Rainfall-Rainday Forecasting Model/
├── Rainfall_Rainday_Forecasting.ipynb   # full CRISP-DM pipeline + Gradio demo
├── data/
│   ├── HRDI_meteo.csv                   # raw monthly meteorological data per station
│   └── df_final.csv                     # cleaned dataset (output of Data Preparation)
├── models/                              # trained LSTM models + scalers, per province/target
│   └── <province>_<target>_lstm.keras / _scaler.joblib
├── requirements.txt
└── README.md
```

## Dataset

`data/HRDI_meteo.csv` contains monthly meteorological observations from weather
stations across 9 Thai provinces (Chiang Mai, Chiang Rai, Kanchanaburi, Kamphaeng
Phet, Mae Hong Son, Nan, Phetchabun, Phitsanulok, Tak), including temperature,
humidity, wind speed, rainfall, rainy days, and other variables. The notebook's
Data Preparation section cleans this into `data/df_final.csv`.

### Data Preprocessing & Challenges

- **Missing weather variables**: filled with the median for that province, falling
  back to the country-wide median if a province has no data at all for a column
- **Outliers**: reduced via per-province Winsorization (1%-99%) instead of dropping rows
- **Insufficient history**: Phitsanulok has only ~17 months of data, which is too
  short for a 12-month seasonal lag, so it's excluded from the Modeling section
- **Forecast error accumulation**: the Gradio demo uses recursive forecasting, so
  longer horizons should be read as rough trends rather than precise predictions

## Setup

1. **Create a virtual environment**

   ```bash
   python3 -m venv venv
   ```

2. **Activate it**

   ```bash
   # macOS / Linux
   source venv/bin/activate

   # Windows
   venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Run all cells from top to bottom**

   ```bash
   jupyter notebook Rainfall_Rainday_Forecasting.ipynb
   ```

## Usage

### Gradio demo

Section 6 builds a Gradio interface that loads the pre-trained models from
`models/` (no retraining needed) and lets you pick a province, target
(RAINFALL/RAINDAY), and forecast horizon in months.

## Evaluation & Results

Both models are evaluated with one-step-ahead rolling forecasts on the most
recent 20% of each province's monthly data:

- Average **R² ≈ 0.64** for both SARIMA and LSTM
- Each model wins on R² for roughly half of the province/target combinations
- MAPE can be very high in months with little or no rainfall (actual values near
  0 inflate the percentage error), so it should be read alongside MAE/RMSE/R²

See section 5 of the notebook for per-province/target metric tables and sample
forecast plots.
