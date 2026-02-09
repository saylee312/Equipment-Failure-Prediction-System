import streamlit as st
import pandas as pd
import requests

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Equipment Failure Prediction",
    page_icon="🛠",
    layout="wide"
)

st.title("🛠 Equipment Failure Prediction System")


st.header("📂 Upload Training Dataset")

train_file = st.file_uploader(
    "Upload Training CSV",
    type=["csv"],
    key="train"
)

if train_file:
    st.dataframe(pd.read_csv(train_file).head())

    if st.button("🚀 Train Model"):
        with st.spinner("Training model..."):
            res = requests.post(
                f"{API_URL}/train",
                files={"file": train_file}
            )

        if res.status_code == 200:
            st.success("Model trained successfully!")
        else:
            st.error(res.text)



st.divider()
st.header("🧪 Upload Testing Dataset")

test_file = st.file_uploader(
    "Upload Testing CSV",
    type=["csv"],
    key="test"
)

if test_file:
    with st.spinner("Running predictions..."):
        res = requests.post(
            f"{API_URL}/predict_csv",
            files={"file": test_file}
        )

    result = res.json()

    st.success(f"Predictions for {result['rows']} rows")
    st.dataframe(pd.DataFrame(result["results"]))



st.divider()
st.header("🔍 Single Equipment Prediction")

FEATURES = [
    "machine_age_years","rotational_speed","torque","tool_wear",
    "vibration_total","process_temperature","temp_diff","power_consumption",
    "pressure","noise_level","last_maintenance_days","operating_hours_per_day",
    "downtime_hours_last_month","inspection_score","energy_efficiency_score",
    "maintenance_level_enc","usage_intensity_enc","operator_experience_enc",
    "maintenance_pressure","power_efficiency_ratio"
]

inputs = {}

cols = st.columns(2)

for i, feat in enumerate(FEATURES):
    with cols[i % 2]:
        inputs[feat] = st.number_input(feat, value=0.0)

if st.button("🔮 Predict Failure"):
    with st.spinner("Analyzing..."):
        res = requests.post(f"{API_URL}/predict", json=inputs)

    result = res.json()

    if result["prediction"] == 1:
        st.error("⚠️ Equipment Failure Predicted")
    else:
        st.success("✅ No Failure Predicted")


st.divider()
st.header("📊 Model Evaluation Metrics")

metrics = requests.get(f"{API_URL}/metrics.json").json()

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", metrics["accuracy"])
m2.metric("Precision", metrics["precision"])
m3.metric("Recall", metrics["recall"])
m4.metric("F1 Score", metrics["f1_score"])

st.subheader("Confusion Matrix")

st.table(pd.DataFrame(
    metrics["confusion_matrix"],
    columns=["Pred NoFail", "Pred Fail"],
    index=["Actual NoFail", "Actual Fail"]
))
