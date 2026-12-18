# Weather Forecasting in Tunisia — Horizon 2027

A **Machine Learning and climatology** project in Python designed to analyze Tunisia's historical weather data (1991–2026) across all **24 governorates** and generate monthly forecasts for **2027** (mean temperature and rainfall occurrence).

## Data and Preprocessing
- **Source**: **ERA5** climate reanalysis (ECMWF / Copernicus) retrieved via the **Open-Meteo** API (104,153 raw daily observations in the analyzed dataset).
- **Cleaning**: kept relevant variables (`date`, `ville`, `latitude`, `longitude`, `temp_moy_c`, `precipitation_mm`), dropped redundant or less complete columns (including `pluie_mm`), excluded the incomplete November 2026 period, and filtered out daily traces below **0.2 mm**.
- **Feature Engineering**: monthly aggregation (mean temperature, cumulative useful rainfall $\ge 0.2\text{ mm}$), governorate encoding (`LabelEncoder`), binary rainfall target (`a_plu`), and scaling (`StandardScaler`) for distance- or margin-based models.
- **Validation**: chronological split without temporal leakage (**train ≤ 2024**, **test 2025–2026**).

## Models and Performance
- **Temperature (regression)**: compared KNN Regressor, Linear Regression, and **Random Forest Regressor** (`n_estimators=100`, `random_state=42`). Selected model: **Random Forest** ($R^2 = 0.967$, $\text{MAE} = 0.96\text{ °C}$, $\text{RMSE} = 1.26\text{ °C}$).
- **Rainfall (binary classification)**: compared **KNN Classifier** (`n_neighbors=23`), Logistic Regression, and SVC (`kernel="rbf"`). Selected model: **KNN ($k=23$)** (Accuracy `94.5%`, F1-score `0.971`), paired with `.predict_proba()[:, 1]`.

## 2027 Results and Future Work
- Retrained the selected models on the full historical dataset to forecast all 12 months of 2027 per governorate (including previews for **Sfax** and comparisons across **Tozeur / Sousse / Siliana**), capturing seasonal and regional contrasts.
- Highlighted the predominance of **“Yes”** months (281 “Yes” vs. 7 “No” out of 288 predicted months in 2027) driven by the monthly rule ($\ge 0.2\text{ mm}$ on at least one day).
- **Future work**: forecast exact monthly rainfall totals in millimeters, add variables (humidity, wind, pressure, radiation), and move to a finer time scale.

## Author
