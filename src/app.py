import json
import os
import sys
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import pandas as pd
import requests
import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.features import add_domain_features

API_URL = os.getenv("API_URL", "").strip()
DEFAULT_MODEL_PATH = Path("models/model.joblib")
DEFAULT_METRICS_PATH = Path("models/model_metrics.json")

REGION_PRESETS: dict[str, dict[str, float]] = {
    "Bay Area (San Francisco)": {
        "MedInc": 6.8,
        "HouseAge": 38.0,
        "AveRooms": 5.6,
        "AveBedrms": 1.1,
        "Population": 1350.0,
        "AveOccup": 2.6,
        "Latitude": 37.76,
        "Longitude": -122.43,
    },
    "Los Angeles Metro": {
        "MedInc": 4.5,
        "HouseAge": 34.0,
        "AveRooms": 5.1,
        "AveBedrms": 1.1,
        "Population": 1650.0,
        "AveOccup": 3.1,
        "Latitude": 34.05,
        "Longitude": -118.25,
    },
    "Central Valley (Fresno)": {
        "MedInc": 2.8,
        "HouseAge": 24.0,
        "AveRooms": 5.2,
        "AveBedrms": 1.1,
        "Population": 1400.0,
        "AveOccup": 3.0,
        "Latitude": 36.74,
        "Longitude": -119.79,
    },
    "California Median Profile": {
        "MedInc": 3.5,
        "HouseAge": 28.0,
        "AveRooms": 5.0,
        "AveBedrms": 1.0,
        "Population": 1400.0,
        "AveOccup": 3.0,
        "Latitude": 35.63,
        "Longitude": -119.57,
    },
}

_SLIDER_STATE_KEYS = (
    ("MedInc", "slider_med_inc"),
    ("HouseAge", "slider_house_age"),
    ("AveRooms", "slider_ave_rooms"),
    ("AveBedrms", "slider_ave_bedrms"),
    ("Population", "slider_population"),
    ("AveOccup", "slider_ave_occup"),
    ("Latitude", "slider_latitude"),
    ("Longitude", "slider_longitude"),
)


@st.cache_resource
def load_local_model(model_path: str = str(DEFAULT_MODEL_PATH)) -> Any:
    """Load and cache the serialized scikit-learn pipeline for standalone mode."""
    return joblib.load(model_path)


def load_model_metrics(
    metrics_path: str = str(DEFAULT_METRICS_PATH),
) -> dict[str, Any] | None:
    """Load saved empirical training metrics and residual quantiles if available."""
    path = Path(metrics_path)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def predict_local(
    payload: dict[str, float], model_path: str = str(DEFAULT_MODEL_PATH)
) -> tuple[float | None, str | None]:
    """Run in-process prediction using the local joblib artifact."""
    path = Path(model_path)
    if not path.exists():
        return (
            None,
            "Local model artifact not found. Run `python src/train.py` or set `API_URL`.",
        )
    try:
        model = load_local_model(str(path))
        input_df = pd.DataFrame([payload])
        prediction = model.predict(input_df)
        return float(prediction[0]) * 100000, None
    except (ValueError, TypeError, OSError):
        return None, "Local model inference failed."


def request_prediction(
    api_url: str, payload: dict[str, float], timeout: int = 30
) -> tuple[float | None, str | None]:
    """Post house features to the prediction API and return scaled value or error."""
    try:
        response = requests.post(api_url, json=payload, timeout=timeout)
        if response.status_code == 200:
            result = response.json()
            # California housing target is in units of $100,000s
            return float(result["predicted_value"]) * 100000, None
        return None, f"API returned status {response.status_code}."
    except requests.exceptions.Timeout:
        return None, "Prediction request timed out. Please try again."
    except requests.exceptions.ConnectionError:
        return (
            None,
            "Could not connect to the prediction service. Please verify the API is running.",
        )
    except requests.exceptions.RequestException:
        return None, "Failed to communicate with the prediction API."
    except (ValueError, KeyError, TypeError):
        return None, "Received an unexpected response format from the API."


def compute_prediction_interval(
    predicted_usd: float, metrics_meta: dict[str, Any] | None
) -> tuple[float, float] | None:
    """Compute an empirical 90% prediction interval from hold-out residual quantiles."""
    if not metrics_meta:
        return None
    resid = metrics_meta.get("residual_stats", {})
    q05 = resid.get("q05")
    q95 = resid.get("q95")
    if q05 is None or q95 is None:
        return None
    low = max(0.0, predicted_usd + float(q05) * 100000.0)
    high = max(low, predicted_usd + float(q95) * 100000.0)
    return low, high


def check_input_warnings(payload: dict[str, float]) -> list[str]:
    """Flag extreme right-tail or structurally inconsistent input values."""
    warnings: list[str] = []
    if payload["AveRooms"] > 20.0:
        warnings.append(
            "Average rooms above 20 sits in the sparse right tail (69 of 20,640 training blocks)."
        )
    if payload["AveBedrms"] > 5.0:
        warnings.append(
            "Average bedrooms above 5 sits in the sparse right tail (45 of 20,640 training blocks)."
        )
    if payload["AveOccup"] > 10.0:
        warnings.append(
            "Average occupancy above 10 sits in the sparse right tail (37 of 20,640 training blocks)."
        )
    if payload["AveBedrms"] > payload["AveRooms"]:
        warnings.append(
            "Average bedrooms exceeds average rooms, which falls outside typical housing geometry."
        )
    return warnings


def _apply_region_preset() -> None:
    """Sync sidebar slider values when the user picks a regional preset."""
    preset_name = st.session_state.get("region_preset")
    if preset_name in REGION_PRESETS:
        values = REGION_PRESETS[preset_name]
        for field_name, state_key in _SLIDER_STATE_KEYS:
            st.session_state[state_key] = values[field_name]


def _ensure_slider_defaults() -> None:
    """Initialize sidebar slider state once from the default Bay Area preset."""
    default_values = REGION_PRESETS["Bay Area (San Francisco)"]
    for field_name, state_key in _SLIDER_STATE_KEYS:
        if state_key not in st.session_state:
            st.session_state[state_key] = default_values[field_name]


def get_user_input() -> dict[str, float]:
    """Collect housing feature inputs and regional presets from the sidebar."""
    _ensure_slider_defaults()
    st.sidebar.selectbox(
        "Region preset",
        list(REGION_PRESETS.keys()),
        key="region_preset",
        on_change=_apply_region_preset,
        help="Populate representative California block-group attributes before adjusting sliders.",
    )

    med_inc = st.sidebar.slider(
        "Median income ($10,000s)",
        0.0,
        15.0,
        step=0.1,
        key="slider_med_inc",
        help="Block-group median household income in tens of thousands of 1990 USD.",
    )
    house_age = st.sidebar.slider(
        "Median house age (years)",
        1.0,
        52.0,
        step=1.0,
        key="slider_house_age",
        help="Median age of housing units in the block group (1990 census max: 52).",
    )
    ave_rooms = st.sidebar.slider(
        "Average rooms per household",
        1.0,
        25.0,
        step=0.1,
        key="slider_ave_rooms",
    )
    ave_bedrms = st.sidebar.slider(
        "Average bedrooms per household",
        0.5,
        6.0,
        step=0.1,
        key="slider_ave_bedrms",
    )
    population = st.sidebar.slider(
        "Block population",
        10.0,
        10000.0,
        step=50.0,
        key="slider_population",
    )
    ave_occup = st.sidebar.slider(
        "Average household occupancy",
        1.0,
        12.0,
        step=0.1,
        key="slider_ave_occup",
    )
    latitude = st.sidebar.slider(
        "Latitude",
        32.5,
        42.0,
        step=0.01,
        key="slider_latitude",
    )
    longitude = st.sidebar.slider(
        "Longitude",
        -124.4,
        -114.1,
        step=0.01,
        key="slider_longitude",
    )

    return {
        "MedInc": float(med_inc),
        "HouseAge": float(house_age),
        "AveRooms": float(ave_rooms),
        "AveBedrms": float(ave_bedrms),
        "Population": float(population),
        "AveOccup": float(ave_occup),
        "Latitude": float(latitude),
        "Longitude": float(longitude),
    }


def _render_diagnostics_tab(metrics_meta: dict[str, Any] | None) -> None:
    """Render model comparison, residual diagnostics, and permutation importance."""
    if not metrics_meta:
        st.info(
            "Empirical metrics file (`models/model_metrics.json`) not found. "
            "Run `python src/train.py` to generate benchmark diagnostics."
        )
        return

    resid = metrics_meta.get("residual_stats", {})
    dstats = metrics_meta.get("dataset_stats", {})

    col1, col2, col3, col4 = st.columns(4)
    cv_mean = resid.get("cv_r2_mean")
    cv_std = resid.get("cv_r2_std", 0.0)
    col1.metric(
        "5-Fold CV R²",
        f"{cv_mean:.4f}" if cv_mean is not None else "N/A",
        f"± {cv_std:.4f}" if cv_mean is not None else None,
    )
    uncens = resid.get("uncensored_rmse")
    col2.metric(
        "Uncensored RMSE (< $500k)",
        f"${uncens * 100000:,.0f}" if uncens is not None else "N/A",
    )
    cens = resid.get("censored_rmse")
    col3.metric(
        "Censored RMSE (>= $500k)",
        f"${cens * 100000:,.0f}" if cens is not None else "N/A",
    )
    col4.metric(
        "Residual Skew / Ratio",
        f"{resid.get('skew', 0.0):.2f}",
        f"RMSE/MAE {resid.get('rmse_mae_ratio', 0.0):.2f}",
    )

    st.subheader("Model Comparison (Hold-Out Split)")
    rows = []
    for entry in sorted(
        metrics_meta.get("models", []),
        key=lambda item: item["metrics"].get("r2", 0.0),
        reverse=True,
    ):
        m = entry["metrics"]
        rows.append(
            {
                "Model": entry["name"],
                "R²": round(float(m["r2"]), 4),
                "RMSE ($100k)": round(float(m["rmse"]), 4),
                "MAE ($100k)": round(float(m["mae"]), 4),
                "MSE": round(float(m["mse"]), 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    perm_rows = metrics_meta.get("permutation_importance", [])
    if perm_rows:
        st.subheader("Hold-Out Permutation Importance (Mean ΔR²)")
        perm_df = pd.DataFrame(perm_rows)
        chart = (
            alt.Chart(perm_df)
            .mark_bar(color="#0f3460")
            .encode(
                x=alt.X("mean_delta_r2:Q", title="Mean R² Drop on Permutation"),
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                tooltip=[
                    alt.Tooltip("feature:N", title="Feature"),
                    alt.Tooltip("mean_delta_r2:Q", title="Mean ΔR²", format=".4f"),
                    alt.Tooltip("std:Q", title="Std", format=".4f"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(chart, width="stretch")

    censored_count = dstats.get("censored_count", 965)
    censored_pct = dstats.get("censored_pct", 4.68)
    st.caption(
        f"Dataset: {dstats.get('total_rows', 20640):,} California block groups "
        f"({metrics_meta.get('train_size', 16512):,} train / "
        f"{metrics_meta.get('test_size', 4128):,} test). "
        f"{censored_count:,} records ({censored_pct:.2f}%) are right-censored at "
        "the 1990 census cap of $500,001."
    )


def main() -> None:
    """Render the Streamlit housing price prediction and diagnostics interface."""
    st.set_page_config(page_title="California Housing Valuation", layout="wide")
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"], table {
            font-variant-numeric: tabular-nums;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    metrics_meta = load_model_metrics()
    active_model_name = (
        metrics_meta.get("best_model", "Trained Regression Pipeline")
        if metrics_meta
        else "Trained Regression Pipeline"
    )

    st.title("California Housing Valuation")
    st.write(
        f"Block-group median house value estimator powered by `{active_model_name}` "
        "on 1990 U.S. Census features (in 1990 USD)."
    )
    st.caption(
        "Inference target: FastAPI backend"
        if API_URL
        else "Inference target: Local serialized model artifact (standalone)"
    )

    st.sidebar.header("Block-Group Inputs")
    user_input = get_user_input()

    tab_explore, tab_diag = st.tabs(
        ["Valuation Explorer", "Model & Residual Diagnostics"]
    )

    with tab_explore:
        if API_URL:
            run_api = st.button("Predict via API", type="primary")
            predicted_val, error_msg = (
                request_prediction(API_URL, user_input)
                if run_api
                else (None, None)
            )
            if not run_api:
                st.info("Adjust inputs in the sidebar and click Predict via API.")
        else:
            predicted_val, error_msg = predict_local(user_input)

        if error_msg is not None:
            st.error(error_msg)
        elif predicted_val is not None:
            interval = compute_prediction_interval(predicted_val, metrics_meta)
            resid_meta = metrics_meta.get("residual_stats", {}) if metrics_meta else {}
            medae_usd = (
                float(resid_meta["medae"]) * 100000
                if "medae" in resid_meta
                else None
            )
            rmse_usd = (
                float(resid_meta["rmse"]) * 100000
                if "rmse" in resid_meta
                else None
            )

            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("Estimated Block Value", f"${predicted_val:,.0f}")
            if interval is not None:
                m_col2.metric(
                    "90% Empirical Error Band",
                    f"${interval[0]:,.0f} – ${interval[1]:,.0f}",
                )
            else:
                m_col2.metric("90% Empirical Error Band", "Unavailable")
            if medae_usd is not None and rmse_usd is not None:
                m_col3.metric(
                    "Typical Hold-Out Error",
                    f"± ${medae_usd:,.0f} MedAE",
                    f"RMSE ${rmse_usd:,.0f}",
                )
            else:
                m_col3.metric("Typical Hold-Out Error", "Unavailable")

            if predicted_val >= 500001.0:
                st.warning(
                    "Estimate reaches or exceeds the $500,001 1990 census cap. "
                    "Upper-tail predictions are compressed by right-censoring in the training data."
                )

        for warning_msg in check_input_warnings(user_input):
            st.info(warning_msg)

        col_map, col_features = st.columns([1.15, 1.0])
        with col_map:
            st.subheader("Selected Coordinates")
            map_df = pd.DataFrame(
                [{"lat": user_input["Latitude"], "lon": user_input["Longitude"]}]
            )
            st.map(map_df, zoom=6)

        with col_features:
            st.subheader("Input & Engineered Features")
            enriched = add_domain_features(pd.DataFrame([user_input])).iloc[0]
            summary_rows = [
                {"Feature": "MedInc ($10k)", "Value": f"{enriched['MedInc']:.2f}"},
                {"Feature": "HouseAge (yr)", "Value": f"{enriched['HouseAge']:.0f}"},
                {"Feature": "AveRooms", "Value": f"{enriched['AveRooms']:.2f}"},
                {"Feature": "AveBedrms", "Value": f"{enriched['AveBedrms']:.2f}"},
                {"Feature": "Population", "Value": f"{enriched['Population']:,.0f}"},
                {"Feature": "AveOccup", "Value": f"{enriched['AveOccup']:.2f}"},
                {
                    "Feature": "BedrmRatio (derived)",
                    "Value": f"{enriched['BedrmRatio']:.3f}",
                },
                {
                    "Feature": "Households (derived)",
                    "Value": f"{enriched['Households']:,.0f}",
                },
                {
                    "Feature": "CoastDist deg (derived)",
                    "Value": f"{enriched['CoastDist']:.2f}",
                },
            ]
            st.dataframe(
                pd.DataFrame(summary_rows), hide_index=True, width="stretch"
            )

    with tab_diag:
        _render_diagnostics_tab(metrics_meta)


if __name__ == "__main__":
    main()
