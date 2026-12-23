"""NYC Taxi Trip Duration Prediction - Streamlit application.

Part 6 (Prediction Application & Deployment) of the Trip Duration Prediction project.

The application uses the artifacts produced by the rest of the team:
    best_model_compressed.joblib   Random Forest regressor (predicts log trip duration)
    preprocessing_pipeline.joblib  Preprocessing pipeline from Member 3
    best_model_info.json           Model information and prediction clipping limits

The model is not retrained here. The application only prepares the input, applies
the saved pipeline, predicts, clips in log space and converts back to seconds.
"""

import json
import os
from datetime import date, datetime, time

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------
# Configuration
# --------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.environ.get("TRIP_DURATION_ARTIFACT_DIR", APP_DIR)

MODEL_FILE = "best_model_compressed.joblib"
PIPELINE_FILE = "preprocessing_pipeline.joblib"
MODEL_INFO_FILE = "best_model_info.json"

# Raw input features expected by the preprocessing pipeline (Member 3).
RAW_FEATURES = [
    "vendor_id",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "store_and_fwd_flag",
    "distance_km",
    "pickup_hour",
    "pickup_dayofweek",
    "pickup_month",
    "is_weekend",
]

EARTH_RADIUS_KM = 6371

# Advisory bounding box for the New York City area (used for a warning only).
NYC_LAT_RANGE = (40.4, 41.1)
NYC_LON_RANGE = (-74.5, -73.5)

# Default values: the previously verified test trip.
DEFAULTS = {
    "vendor_id": 2,
    "passenger_count": 1,
    "store_and_fwd_flag": "N",
    "pickup_latitude": 40.767937,
    "pickup_longitude": -73.982155,
    "dropoff_latitude": 40.765602,
    "dropoff_longitude": -73.964630,
    "pickup_date": date(2016, 3, 14),
    "pickup_time": time(17, 24),
}

# Evaluation results reported by the project team.
DOCUMENTED_METRICS = {
    "Test RMSE": "293.26 seconds",
    "Test R\u00b2": "0.8004",
    "Cross-validation RMSE": "317.20 seconds",
}


# --------------------------------------------------
# Prediction logic (shared with the notebook tests)
# --------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres (same formula as feature engineering)."""
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    return float(EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(a)))


def build_raw_features(
    vendor_id,
    passenger_count,
    store_and_fwd_flag,
    pickup_latitude,
    pickup_longitude,
    dropoff_latitude,
    dropoff_longitude,
    pickup_datetime,
):
    """Build the one-row raw DataFrame expected by the preprocessing pipeline."""
    distance_km = haversine_km(
        pickup_latitude, pickup_longitude, dropoff_latitude, dropoff_longitude
    )

    return pd.DataFrame(
        [
            {
                "vendor_id": vendor_id,
                "passenger_count": passenger_count,
                "pickup_longitude": pickup_longitude,
                "pickup_latitude": pickup_latitude,
                "dropoff_longitude": dropoff_longitude,
                "dropoff_latitude": dropoff_latitude,
                "store_and_fwd_flag": store_and_fwd_flag,
                "distance_km": distance_km,
                "pickup_hour": pickup_datetime.hour,
                "pickup_dayofweek": pickup_datetime.weekday(),
                "pickup_month": pickup_datetime.month,
                "is_weekend": int(pickup_datetime.weekday() >= 5),
            }
        ]
    )[RAW_FEATURES]


def predict_duration(model, preprocessing_pipeline, model_info, raw_df):
    """Preprocess, predict log duration, clip, and convert to seconds."""
    pipeline_columns = list(
        getattr(preprocessing_pipeline, "feature_names_in_", RAW_FEATURES)
    )
    raw_df = raw_df[pipeline_columns]

    transformed = preprocessing_pipeline.transform(raw_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)

    model_features = list(model.feature_names_in_)
    if transformed.shape[1] != len(model_features):
        raise ValueError(
            f"The pipeline produced {transformed.shape[1]} features, "
            f"but the model expects {len(model_features)}."
        )

    # The model was trained with these exact feature names.
    model_input = pd.DataFrame(transformed, columns=model_features)

    prediction_log = float(model.predict(model_input)[0])
    clipped_log = float(
        np.clip(prediction_log, model_info["clip_low_log"], model_info["clip_high_log"])
    )

    return {
        "seconds": float(np.expm1(clipped_log)),
        "log_prediction": prediction_log,
        "clipped_log_prediction": clipped_log,
        "was_clipped": clipped_log != prediction_log,
    }


def format_duration(seconds):
    """Format seconds as 'M min S s'."""
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes} min {secs:02d} s"


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def _is_number(value):
    return (
        value is not None
        and isinstance(value, (int, float, np.integer, np.floating))
        and bool(np.isfinite(value))
    )


def validate_inputs(
    *,
    vendor_id,
    passenger_count,
    store_and_fwd_flag,
    pickup_latitude,
    pickup_longitude,
    dropoff_latitude,
    dropoff_longitude,
    pickup_date,
    pickup_time,
):
    """Return (errors, warnings). Errors block the prediction; warnings do not."""
    errors, warnings = [], []

    coordinates = [
        ("Pickup latitude", pickup_latitude, -90, 90),
        ("Pickup longitude", pickup_longitude, -180, 180),
        ("Dropoff latitude", dropoff_latitude, -90, 90),
        ("Dropoff longitude", dropoff_longitude, -180, 180),
    ]
    for label, value, low, high in coordinates:
        if not _is_number(value):
            errors.append(f"{label} is missing or not a valid number.")
        elif not low <= value <= high:
            errors.append(f"{label} must be between {low} and {high}.")

    if vendor_id not in (1, 2):
        errors.append("Vendor ID must be 1 or 2.")

    if (
        not _is_number(passenger_count)
        or int(passenger_count) != passenger_count
        or not 1 <= passenger_count <= 6
    ):
        errors.append("Passenger count must be a whole number from 1 to 6.")

    if store_and_fwd_flag not in ("N", "Y"):
        errors.append("Store-and-forward flag must be N or Y.")

    if pickup_date is None:
        errors.append("Pickup date is missing.")
    if pickup_time is None:
        errors.append("Pickup time is missing.")

    if errors:
        return errors, warnings

    points = [
        (pickup_latitude, pickup_longitude),
        (dropoff_latitude, dropoff_longitude),
    ]
    outside_nyc = any(
        not (
            NYC_LAT_RANGE[0] <= lat <= NYC_LAT_RANGE[1]
            and NYC_LON_RANGE[0] <= lon <= NYC_LON_RANGE[1]
        )
        for lat, lon in points
    )
    if outside_nyc:
        warnings.append(
            "At least one location is outside the New York City area. The model was "
            "trained on NYC taxi trips, so this estimate may be unreliable."
        )

    if points[0] == points[1]:
        warnings.append(
            "Pickup and dropoff locations are identical, so the trip distance is 0 km."
        )

    return errors, warnings


# --------------------------------------------------
# Artifact loading
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the compressed model, the preprocessing pipeline and the model info."""
    paths = {
        MODEL_FILE: os.path.join(ARTIFACT_DIR, MODEL_FILE),
        PIPELINE_FILE: os.path.join(ARTIFACT_DIR, PIPELINE_FILE),
        MODEL_INFO_FILE: os.path.join(ARTIFACT_DIR, MODEL_INFO_FILE),
    }
    missing = [name for name, path in paths.items() if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            f"Missing required file(s) in {ARTIFACT_DIR}: {', '.join(missing)}"
        )

    model = joblib.load(paths[MODEL_FILE])
    preprocessing_pipeline = joblib.load(paths[PIPELINE_FILE])
    with open(paths[MODEL_INFO_FILE], "r", encoding="utf-8") as file:
        model_info = json.load(file)

    for key in ("clip_low_log", "clip_high_log"):
        if key not in model_info:
            raise KeyError(f"'{key}' not found in {MODEL_INFO_FILE}.")

    return model, preprocessing_pipeline, model_info


# --------------------------------------------------
# Interface
# --------------------------------------------------

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@600;700&display=swap');

:root {
  --asphalt: #1F2933;
  --cab: #F2B705;
  --cab-dark: #C99700;
  --cab-light: #FFC933;
  --paper: #F5F6F7;
  --card: #FFFFFF;
  --line: #D5DAE0;
  --ink: #1B2229;
  --muted: #5B6670;
}

.stApp {
  font-family: 'Barlow', 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
  color: var(--ink);
}

.block-container {
  max-width: 1080px;
  padding-top: 1.6rem;
  padding-bottom: 3rem;
}

footer { visibility: hidden; }

/* Header */
.app-header {
  background: var(--asphalt);
  border-bottom: 5px solid var(--cab);
  border-radius: 6px 6px 0 0;
  padding: 1.5rem 1.75rem 1.3rem 1.75rem;
  margin-bottom: 1.4rem;
}
.app-header-title {
  font-family: 'Barlow Condensed', 'Arial Narrow', 'Barlow', Arial, sans-serif;
  font-weight: 700;
  font-size: 2.3rem;
  line-height: 1.1;
  letter-spacing: 0.01em;
  color: #FFFFFF;
}
.app-header-sub {
  margin-top: 0.4rem;
  font-size: 1.02rem;
  color: #C9D1D9;
}

/* Input sections */
.st-key-pickup_card,
.st-key-dropoff_card,
.st-key-trip_card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 1.1rem 1.25rem 0.5rem 1.25rem;
  margin-bottom: 0.9rem;
}
.section-title {
  font-family: 'Barlow Condensed', 'Arial Narrow', 'Barlow', Arial, sans-serif;
  font-weight: 600;
  font-size: 1.35rem;
  color: var(--asphalt);
  padding-bottom: 0.4rem;
  margin-bottom: 0.7rem;
  border-bottom: 1px solid var(--line);
}
.stApp label p {
  color: var(--ink);
  font-weight: 500;
}
div[data-testid="stForm"] {
  border: none;
  padding: 0;
  background: transparent;
}

/* Predict button */
div[data-testid="stFormSubmitButton"] button,
.stFormSubmitButton button {
  background: var(--cab);
  color: var(--ink);
  border: 1px solid var(--cab-dark);
  border-radius: 4px;
  font-weight: 600;
  font-size: 1.05rem;
  padding: 0.65rem 2rem;
  min-width: 14rem;
}
div[data-testid="stFormSubmitButton"] button:hover,
.stFormSubmitButton button:hover {
  background: var(--cab-light);
  color: var(--ink);
  border-color: var(--cab-dark);
}
div[data-testid="stFormSubmitButton"] button:focus-visible,
.stFormSubmitButton button:focus-visible {
  outline: 3px solid var(--asphalt);
  outline-offset: 2px;
}

/* Result */
.result-panel {
  background: var(--card);
  border: 1px solid var(--line);
  border-left: 6px solid var(--cab);
  border-radius: 6px;
  padding: 1.3rem 1.6rem 1.1rem 1.6rem;
  margin: 1.2rem 0 0.8rem 0;
}
.result-heading {
  font-family: 'Barlow Condensed', 'Arial Narrow', 'Barlow', Arial, sans-serif;
  font-weight: 600;
  font-size: 1.35rem;
  color: var(--asphalt);
  margin-bottom: 0.8rem;
}
.result-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 1.2rem 2.8rem;
  align-items: flex-end;
}
.result-label {
  color: var(--muted);
  font-size: 0.92rem;
  margin-bottom: 0.15rem;
}
.result-main {
  font-family: 'Barlow Condensed', 'Arial Narrow', 'Barlow', Arial, sans-serif;
  font-weight: 700;
  font-size: 3.1rem;
  line-height: 1;
  color: var(--asphalt);
}
.result-secondary {
  font-size: 1.5rem;
  font-weight: 600;
  color: var(--ink);
}
.result-note {
  margin-top: 1rem;
  color: var(--muted);
  font-size: 0.92rem;
}
</style>
"""


def render_header():
    st.markdown(
        '<div class="app-header">'
        '<div class="app-header-title">NYC Taxi Trip Duration Prediction</div>'
        '<div class="app-header-sub">Estimate how long a taxi trip will take from its '
        "pickup and dropoff locations, passengers and departure time.</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def section_title(text):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def render_result(seconds, distance_km, was_clipped):
    minutes = seconds / 60
    note = (
        "Straight-line (Haversine) distance. The estimate comes from the trained Random "
        "Forest model; real trips also depend on route and traffic."
    )
    if was_clipped:
        note += (
            " The raw model output was limited to the allowed range stored with the model."
        )

    html = "".join(
        [
            '<div class="result-panel" role="status" aria-live="polite">',
            '<div class="result-heading">Estimated trip duration</div>',
            '<div class="result-grid">',
            '<div><div class="result-label">Duration</div>',
            f'<div class="result-main">{format_duration(seconds)}</div></div>',
            '<div><div class="result-label">Minutes</div>',
            f'<div class="result-secondary">{minutes:.2f} min</div></div>',
            '<div><div class="result-label">Seconds</div>',
            f'<div class="result-secondary">{seconds:,.2f} s</div></div>',
            '<div><div class="result-label">Trip distance</div>',
            f'<div class="result-secondary">{distance_km:.2f} km</div></div>',
            "</div>",
            f'<div class="result-note">{note}</div>',
            "</div>",
        ]
    )
    st.markdown(html, unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="NYC Taxi Trip Duration Prediction",
        page_icon="\U0001F695",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_header()

    try:
        with st.spinner("Loading the trained model. This can take a minute the first time."):
            model, preprocessing_pipeline, model_info = load_artifacts()
    except Exception as exc:  # noqa: BLE001 - shown to the user
        st.error(
            "The model could not be loaded. Make sure "
            f"`{MODEL_FILE}`, `{PIPELINE_FILE}` and `{MODEL_INFO_FILE}` are in the "
            "same folder as `app.py`."
        )
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    with st.form("trip_form"):
        pickup_column, dropoff_column = st.columns(2, gap="medium")

        with pickup_column:
            with st.container(key="pickup_card"):
                section_title("Pickup location")
                lat_col, lon_col = st.columns(2)
                pickup_latitude = lat_col.number_input(
                    "Pickup latitude",
                    value=DEFAULTS["pickup_latitude"],
                    min_value=-90.0,
                    max_value=90.0,
                    step=0.0001,
                    format="%.6f",
                    key="pickup_latitude",
                )
                pickup_longitude = lon_col.number_input(
                    "Pickup longitude",
                    value=DEFAULTS["pickup_longitude"],
                    min_value=-180.0,
                    max_value=180.0,
                    step=0.0001,
                    format="%.6f",
                    key="pickup_longitude",
                )

        with dropoff_column:
            with st.container(key="dropoff_card"):
                section_title("Dropoff location")
                lat_col, lon_col = st.columns(2)
                dropoff_latitude = lat_col.number_input(
                    "Dropoff latitude",
                    value=DEFAULTS["dropoff_latitude"],
                    min_value=-90.0,
                    max_value=90.0,
                    step=0.0001,
                    format="%.6f",
                    key="dropoff_latitude",
                )
                dropoff_longitude = lon_col.number_input(
                    "Dropoff longitude",
                    value=DEFAULTS["dropoff_longitude"],
                    min_value=-180.0,
                    max_value=180.0,
                    step=0.0001,
                    format="%.6f",
                    key="dropoff_longitude",
                )

        with st.container(key="trip_card"):
            section_title("Trip information")
            c1, c2, c3, c4, c5 = st.columns(5)
            vendor_id = c1.selectbox(
                "Vendor ID",
                options=[1, 2],
                index=[1, 2].index(DEFAULTS["vendor_id"]),
                key="vendor_id",
            )
            passenger_count = c2.number_input(
                "Passengers",
                min_value=1,
                max_value=6,
                value=DEFAULTS["passenger_count"],
                step=1,
                key="passenger_count",
            )
            store_and_fwd_flag = c3.selectbox(
                "Store-and-forward flag",
                options=["N", "Y"],
                index=["N", "Y"].index(DEFAULTS["store_and_fwd_flag"]),
                help=(
                    "Y if the trip record was held in the vehicle's memory before "
                    "being sent to the vendor; N otherwise."
                ),
                key="store_and_fwd_flag",
            )
            pickup_date = c4.date_input(
                "Pickup date",
                value=DEFAULTS["pickup_date"],
                min_value=date(2000, 1, 1),
                max_value=date(2100, 12, 31),
                key="pickup_date",
            )
            pickup_time = c5.time_input(
                "Pickup time",
                value=DEFAULTS["pickup_time"],
                key="pickup_time",
            )

        submitted = st.form_submit_button("Predict trip duration", type="primary")

    if submitted:
        inputs = {
            "vendor_id": vendor_id,
            "passenger_count": passenger_count,
            "store_and_fwd_flag": store_and_fwd_flag,
            "pickup_latitude": pickup_latitude,
            "pickup_longitude": pickup_longitude,
            "dropoff_latitude": dropoff_latitude,
            "dropoff_longitude": dropoff_longitude,
            "pickup_date": pickup_date,
            "pickup_time": pickup_time,
        }
        errors, warnings = validate_inputs(**inputs)

        for message in warnings:
            st.warning(message)

        if errors:
            st.error(
                "**Check these inputs before predicting:**\n"
                + "\n".join(f"- {message}" for message in errors)
            )
        else:
            try:
                pickup_datetime = datetime.combine(pickup_date, pickup_time)
                raw_df = build_raw_features(
                    vendor_id=vendor_id,
                    passenger_count=int(passenger_count),
                    store_and_fwd_flag=store_and_fwd_flag,
                    pickup_latitude=pickup_latitude,
                    pickup_longitude=pickup_longitude,
                    dropoff_latitude=dropoff_latitude,
                    dropoff_longitude=dropoff_longitude,
                    pickup_datetime=pickup_datetime,
                )
                result = predict_duration(
                    model, preprocessing_pipeline, model_info, raw_df
                )
            except Exception as exc:  # noqa: BLE001 - shown to the user
                st.error(
                    "The prediction could not be completed. Check the inputs and try again."
                )
                with st.expander("Technical details"):
                    st.code(f"{type(exc).__name__}: {exc}")
            else:
                render_result(
                    result["seconds"],
                    float(raw_df.loc[0, "distance_km"]),
                    result["was_clipped"],
                )
                with st.expander("Features sent to the model"):
                    st.dataframe(
                        raw_df.iloc[0].astype(str).rename("value").to_frame()
                    )

    with st.expander("About this model"):
        st.markdown(
            f"- **Model:** {model_info.get('best_model', 'Random Forest Regressor')}\n"
            f"- **Trees:** {len(model.estimators_)}\n"
            f"- **Input features:** {model.n_features_in_}\n"
            "- **Target:** log-transformed trip duration, converted back to seconds"
        )
        st.table(
            pd.DataFrame(
                {"Metric": list(DOCUMENTED_METRICS), "Value": list(DOCUMENTED_METRICS.values())}
            ).set_index("Metric")
        )


if __name__ == "__main__":
    main()
