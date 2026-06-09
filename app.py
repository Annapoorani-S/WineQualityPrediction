import streamlit as st
import numpy as np
import joblib

# Load model + features
model = joblib.load("wine_model.pkl")
features = joblib.load("features.pkl")

# Page config
st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="centered"
)

# Title
st.title("🍷 Wine Quality Prediction")
st.markdown("Predict wine quality based on chemical properties")

st.divider()

# Sidebar for inputs
st.sidebar.header("🔬 Wine Features")

inputs = []

for feature in features:
    value = st.sidebar.slider(
        feature,
        min_value=0.0,
        max_value=20.0,
        value=5.0,
        step=0.1
    )
    inputs.append(value)

inputs = np.array(inputs).reshape(1, -1)

st.subheader("📊 Input Summary")

st.write(dict(zip(features, inputs[0])))

st.divider()

# Prediction button
if st.button("🍷 Predict Wine Quality"):
    prediction = model.predict(inputs)[0]

    st.success(f"Predicted Wine Quality: **{prediction}**")

    # Simple interpretation
    if prediction >= 7:
        st.balloons()
        st.info("🍷 Excellent Quality Wine")
    elif prediction >= 5:
        st.info("🍷 Medium Quality Wine")
    else:
        st.warning("🍷 Low Quality Wine")