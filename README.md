# NYC Taxi Trip Duration Prediction

A Machine Learning regression project predicting the duration (in seconds and minutes) of New York City taxi trips using spatial, temporal, and trip features. Built for the Machine Learning course at **Helwan National University – Faculty of Computers and Information Technology**.

---

## Project Overview

- **Problem Type:** Supervised Regression
- **Target Variable:** `trip_duration` (transformed with `np.log1p` during training, converted back with `np.expm1` at inference with log-space clipping)
- **Dataset:** NYC Taxi Trip Duration (`1,458,644` original rows → `1,453,839` cleaned rows after removing `4,805` invalid/outlier records, `0.33%`)
- **Final Features (12):** `vendor_id`, `passenger_count`, `pickup_longitude`, `pickup_latitude`, `dropoff_longitude`, `dropoff_latitude`, `store_and_fwd_flag`, `distance_km` (Haversine), `pickup_hour`, `pickup_dayofweek`, `pickup_month`, `is_weekend`
- **Data Leakage Prevention:** Dropped `id`, `pickup_datetime`, and `dropoff_datetime` before splitting. Fitted preprocessing (`OneHotEncoder` + `StandardScaler`) on the training set only.

---

## Repository Structure

```text
Trip-Duration-Prediction/
├── 1_EDA.ipynb                             # Part 1: Exploratory Data Analysis
├── 02_Data_Cleaning/                       # Part 2: Data Cleaning notebook & summary
├── 03_Feature_Engineering_Preprocessing/   # Part 3: Feature engineering & saved pipeline
├── 04_Regression_Models/                   # Part 4: Baseline & tuned regression models
├── 05_Model_Optimization_Evaluation/       # Part 5: Cross-validation, GridSearchCV & metrics
├── 06_Deployment_App/                      # Part 6: Streamlit prediction web application
├── .gitignore
└── README.md
