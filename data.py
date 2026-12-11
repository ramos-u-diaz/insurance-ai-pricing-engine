"""Streamlit demo: a thin client for the pricing API.

    python -m uvicorn insurance_pricing.api:app --port 8000     # terminal 1
    python -m streamlit run app.py                              # terminal 2

The app sends only the 7 raw policy fields. Feature engineering happens inside
the saved model, so the UI cannot drift from training. Set API_URL to point
at a deployed API (default: http://localhost:8000).
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 10

st.set_page_config(page_title="Insurance Pricing Engine", page_icon="🚗", layout="wide")

st.title("🚗 Insurance Frequency Pricing Engine")
st.markdown("*XGBoost (Poisson objective), served through a FastAPI container*")
st.divider()


# ── Model info from the API (nothing hardcoded) ──────────────────────────────
def fetch_model_info() -> dict:
    response = requests.get(f"{API_URL}/model-info", timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


try:
    info = fetch_model_info()
except requests.HTTPError as exc:
    # The API is up but refused the request: usually an out-of-date api.py
    st.error(
        f"The API at {API_URL} is running but returned HTTP "
        f"{exc.response.status_code} for /model-info. "
        "Make sure api.py is the latest version, then restart the API."
    )
    st.stop()
except requests.RequestException:
    st.error(f"Cannot reach the pricing API at {API_URL}.")
    st.code("python -m uvicorn insurance_pricing.api:app --port 8000", language="bash")
    st.stop()

test_metrics = (info.get("metrics") or {}).get("test", {})
portfolio_avg = test_metrics.get("actual_freq")

with st.sidebar:
    st.header("Model Info")
    st.metric("Model version", info["model_version"])
    if test_metrics:
        st.caption("Held-out test set")
        st.metric("Gini (ranking)", test_metrics["gini"])
        st.metric("Poisson deviance", test_metrics["poisson_deviance"])
        st.metric("Predicted freq", test_metrics["pred_freq"])
        st.metric("Actual freq", test_metrics["actual_freq"])
    else:
        st.caption("No metrics found next to the model.")
    st.divider()
    st.caption(f"API: {API_URL}")

# ── Input form ───────────────────────────────────────────────────────────────
st.subheader("Policy Details")
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Driver Profile**")
    driv_age = st.slider("Driver Age", min_value=18, max_value=100, value=35)
    bonus_malus = st.slider("Bonus Malus", min_value=50, max_value=230, value=60,
                            help="50 = best driver, 230 = worst")
    area = st.selectbox("Area", ["A", "B", "C", "D", "E", "F"], index=2,
                        help="A = rural, F = dense urban")
    density = st.number_input("Population Density", min_value=1, max_value=27000, value=1500)

with col2:
    st.markdown("**Vehicle Profile**")
    veh_power = st.slider("Vehicle Power", min_value=4, max_value=15, value=6)
    veh_age = st.slider("Vehicle Age", min_value=0, max_value=100, value=5)
    veh_gas = st.selectbox("Fuel Type", ["Regular", "Diesel"])

st.divider()


def risk_tier(ratio: float) -> str:
    """Tier relative to the portfolio average frequency."""
    if ratio < 1:
        return "Low Risk"
    if ratio < 2:
        return "Medium Risk"
    if ratio < 4:
        return "High Risk"
    return "Very High Risk"


# ── Score ────────────────────────────────────────────────────────────────────
if st.button("Calculate Expected Frequency", type="primary", use_container_width=True):
    policy = {
        "DrivAge": driv_age, "VehAge": veh_age, "VehPower": veh_power,
        "BonusMalus": bonus_malus, "Area": area, "VehGas": veh_gas,
        "Density": int(density),
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=policy, timeout=TIMEOUT)
    except requests.RequestException as exc:
        st.error(f"Request to the API failed: {exc}")
        st.stop()

    if response.status_code == 422:
        st.error("The API rejected this policy:")
        st.json(response.json()["detail"])
        st.stop()
    response.raise_for_status()

    frequency = response.json()["expected_claims_per_year"]

    st.subheader("Prediction Results")
    col3, col4, col5 = st.columns(3)
    col3.metric("Expected Claims / Year", f"{frequency:.4f}")
    col4.metric("Expected Claims / Year %", f"{frequency * 100:.2f}%")
    if portfolio_avg:
        col5.metric("Risk Tier", risk_tier(frequency / portfolio_avg))

    with st.expander("View the policy sent to the API"):
        st.json(policy)

    if portfolio_avg:
        st.info(
            f"This policy is expected to generate **{frequency:.4f} claims per year**. "
            f"The portfolio average on the test set is **{portfolio_avg:.4f}**, "
            f"so this policy is **{frequency / portfolio_avg:.1f}x** the average."
        )
