"""Streamlit app for heart disease prediction."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/heart_model.joblib")


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        st.error("Model not found. Run `python train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")
    st.title("Heart Disease Prediction")
    st.write("Enter patient details to predict heart disease risk.")

    artifacts = load_artifacts()
    features = artifacts["features"]

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
        cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
        chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 (0/1)", [0, 1])

    with col2:
        restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
        thalach = st.number_input("Max Heart Rate", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Angina (0/1)", [0, 1])
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0)
        slope = st.selectbox("Slope (0-2)", [0, 1, 2])
        ca = st.selectbox("Major Vessels (0-3)", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia (1-3)", [1, 2, 3])

    input_data = pd.DataFrame(
        [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
        columns=[
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal",
        ],
    )

    if st.button("Predict", type="primary"):
        X = input_data[features]
        X_scaled = artifacts["scaler"].transform(X)
        prediction = artifacts["model"].predict(X_scaled)[0]
        probability = artifacts["model"].predict_proba(X_scaled)[0][1]

        if prediction == 1:
            st.error(f"Heart disease detected (confidence: {probability:.1%})")
        else:
            st.success(f"No heart disease detected (confidence: {1 - probability:.1%})")


if __name__ == "__main__":
    main()
