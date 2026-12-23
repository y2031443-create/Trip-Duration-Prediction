# NYC Taxi Trip Duration Prediction – Prediction Application

## Project Overview

This project predicts the duration of a New York City taxi trip with a trained
Random Forest regression model. This repository part (Member 6) contains the
Streamlit prediction application that connects the trained model and the
preprocessing pipeline developed by the other team members to a browser interface.

The application is not publicly deployed. It runs locally, or through a temporary
Google Colab proxy link for testing.

## Best Model and Evaluation

| Item | Value |
|---|---|
| Model | Random Forest Regressor |
| Parameters | `max_depth=None`, `max_features=0.5`, `min_samples_leaf=2` |
| Trees | 50 |
| Input features | 12 |
| Test RMSE | 293.2585 seconds |
| Test R² | 0.800419 |
| Cross-validation RMSE | 317.1961 seconds |

The model predicts log-transformed trip duration. The application clips the log
prediction with `clip_low_log` and `clip_high_log` from `best_model_info.json`,
then converts it to seconds with `np.expm1`.

The original model (about 2.141 GB) was compressed with
`joblib.dump(model, path, compress=3)` to `best_model_compressed.joblib`
(about 0.694 GB). Predictions on 10 rows of `X_test.csv` were identical to the
original (maximum difference 0.0), so the application uses the compressed file.

## Application Features

- Pickup and dropoff coordinates, grouped in separate sections.
- Trip information: vendor ID, passenger count, store-and-forward flag, pickup date and time.
- Automatic straight-line (Haversine) distance calculation.
- Result in minutes and seconds, with the trip distance.
- Input validation with clear messages for missing or invalid values, and a warning
  for locations outside the New York City area.

## Project Files

| File | Description |
|---|---|
| `app.py` | Streamlit prediction application |
| `requirements.txt` | Python package versions |
| `README.md` | This document |
| `.streamlit/config.toml` | Light theme for the interface |
| `best_model_compressed.joblib` | Compressed Random Forest model (not stored in Git, see below) |
| `preprocessing_pipeline.joblib` | Preprocessing pipeline from Member 3 |
| `best_model_info.json` | Model information and prediction clipping limits |
| `Part6_Final_Prediction_Application_Deployment.ipynb` | Notebook that verifies the artifacts, builds and tests the application |

### Model file

`best_model_compressed.joblib` is about 0.694 GB, which is too large for a normal
Git commit. Obtain it from the team's shared project storage (or from Git LFS if the
repository owner enabled it) and place it in the same folder as `app.py`.

## Installation

```bash
pip install -r requirements.txt
```

The model was saved with scikit-learn 1.6.1. Use the pinned versions to avoid
version-mismatch warnings when loading it.

## Run the Application

Place `app.py`, `best_model_compressed.joblib`, `preprocessing_pipeline.joblib`
and `best_model_info.json` in one folder, then run:

```bash
streamlit run app.py
```

To load the files from another folder, set `TRIP_DURATION_ARTIFACT_DIR` to that folder.

### Google Colab (temporary testing only)

The notebook starts Streamlit on port 8501 and prints a temporary Colab proxy link.
It disables CORS and XSRF protection and WebSocket compression so the app works through
the proxy. Do not use these settings in a production deployment.

## Prediction Workflow

1. The user enters locations, vendor, passengers, store-and-forward flag, date and time.
2. The inputs are validated.
3. The distance is calculated with the Haversine formula (Earth radius 6371 km).
4. `pickup_hour`, `pickup_dayofweek`, `pickup_month` and `is_weekend` are derived from the date and time.
5. A one-row DataFrame with the 12 raw features is built in the order the pipeline expects.
6. `preprocessing_pipeline.joblib` transforms the row.
7. The result is placed in a DataFrame whose columns are `model.feature_names_in_`.
8. The Random Forest predicts the log duration.
9. The prediction is clipped to the limits in `best_model_info.json`.
10. `np.expm1` converts it to seconds, shown in minutes and seconds.

## Member 6 Contribution

Prediction Application & Deployment: the Streamlit interface, input validation,
integration with the saved model and preprocessing pipeline, model compression check,
`requirements.txt`, this README, application testing, and preparation of the
`person6-deployment` branch. The model and preprocessing pipeline were not retrained
or modified.
