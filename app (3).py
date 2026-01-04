import streamlit as st
import joblib
import pandas as pd
from sklearn.datasets import load_wine

# Load Wine dataset for feature & target names
wine = load_wine()
feature_names = wine.feature_names
target_names = wine.target_names

# Load trained model
rf_model = joblib.load("wine_rf_model.pkl")

# Streamlit UI
st.set_page_config(page_title="🍷 Wine Classifier", layout="wide")

st.markdown("<h1 style='text-align: center; color: darkred;'>🍷 Wine Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Predict the wine class based on chemical measurements</p>", unsafe_allow_html=True)

# Input sliders in multiple columns (split into 3 columns for 13 features)
st.subheader("🔬 Input Wine Features")
cols = st.columns(3)
inputs = []
for i, feature in enumerate(feature_names):
    with cols[i % 3]:
        val = st.slider(f"{feature}", float(X[:, i].min()), float(X[:, i].max()), float(X[:, i].mean()), 0.01)
        inputs.append(val)

# Predict button
if st.button("🌟 Predict Wine Class 🌟"):
    input_df = pd.DataFrame([inputs], columns=feature_names)
    prediction = rf_model.predict(input_df)
    class_name = target_names[prediction[0]]
    st.success(f"✅ Predicted Wine class: **{class_name}**")
    st.subheader("Your Input Measurements")
    st.table(input_df)

# Footer
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Made with ❤️ using Streamlit & Random Forest</p>", unsafe_allow_html=True)
