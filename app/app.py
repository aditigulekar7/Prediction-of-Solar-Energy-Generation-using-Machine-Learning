# ============================================
# FILE NAME: app.py
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Solar Energy Prediction",
    page_icon="☀️",
    layout="wide"
)

# ============================================
# CUSTOM CSS
# ============================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.title {
    font-size:40px;
    color:#ff6600;
    text-align:center;
    font-weight:bold;
}

.subtitle {
    font-size:20px;
    text-align:center;
    color:#444444;
}

.result-box {
    background-color:white;
    padding:20px;
    border-radius:10px;
    text-align:center;
    box-shadow:2px 2px 10px rgba(0,0,0,0.2);
}

</style>
""", unsafe_allow_html=True)

# ============================================
# LOAD MODEL & DATASET
# ============================================


# ============================================
# LOAD MODEL & DATASET
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model Path
model_path = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "solar_model.pkl"
)

# Dataset Path
data_path = os.path.join(
    BASE_DIR,
    "..",
    "dataset",
    "solar_data.csv"
)

# Load Files
model = joblib.load(model_path)

df = pd.read_csv(data_path)

# ============================================
# HEADER
# ============================================

st.markdown(
    '<p class="title">☀️ Solar Energy Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning Based Solar Power Forecasting</p>',
    unsafe_allow_html=True
)

# ============================================
# SIDEBAR
# ============================================

menu = st.sidebar.selectbox(
    "Select Menu",
    [
        "Home",
        "Dataset",
        "Prediction"
    ]
)

# ============================================
# HOME PAGE
# ============================================

if menu == "Home":

    st.header("📌 Project Overview")

    st.write("""
    This project predicts solar energy generation
    using weather conditions and Machine Learning.
    """)

# ============================================
# DATASET PAGE
# ============================================

elif menu == "Dataset":

    st.header("📊 Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Dataset Shape")

    st.write(df.shape)

    st.subheader("Missing Values")

    st.write(df.isnull().sum())

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

# ============================================
# PREDICTION PAGE
# ============================================

elif menu == "Prediction":

    st.header("🔍 Enter Weather Parameters")

    col1, col2 = st.columns(2)

    with col1:

        temperature = st.number_input(
            "Temperature",
            value=25.0
        )

        humidity = st.number_input(
            "Humidity",
            value=60.0
        )

        pressure = st.number_input(
            "Pressure",
            value=1013.0
        )

        cloud_cover = st.slider(
            "Cloud Cover",
            0,
            100,
            20
        )

        radiation = st.number_input(
            "Solar Radiation",
            value=500.0
        )

    with col2:

        wind_speed_10m = st.number_input(
            "Wind Speed 10m",
            value=5.0
        )

        wind_speed_80m = st.number_input(
            "Wind Speed 80m",
            value=7.0
        )

        wind_gust = st.number_input(
            "Wind Gust",
            value=10.0
        )

        zenith = st.number_input(
            "Zenith",
            value=45.0
        )

        azimuth = st.number_input(
            "Azimuth",
            value=180.0
        )

    # ============================================
    # PREDICTION BUTTON
    # ============================================

    if st.button("⚡ Predict Solar Power"):

        input_data = np.array([[

            temperature,
            humidity,
            pressure,
            0,
            0,
            cloud_cover,
            0,
            0,
            0,
            radiation,
            wind_speed_10m,
            0,
            wind_speed_80m,
            0,
            wind_speed_80m,
            0,
            wind_gust,
            0,
            zenith,
            azimuth

        ]])

        # ============================================
        # MODEL PREDICTION
        # ============================================

        prediction = model.predict(input_data)

        # ============================================
        # RESULT
        # ============================================

        st.markdown(f"""
        <div class="result-box">
            <h2>⚡ Predicted Solar Power Generation</h2>
            <h1 style="color:green;">
                {prediction[0]:.2f} kW
            </h1>
        </div>
        """, unsafe_allow_html=True)

        # ============================================
        # STATUS MESSAGE
        # ============================================

        if prediction[0] > 2000:
            st.success("Excellent Solar Power Generation ☀️")

        elif prediction[0] > 1000:
            st.info("Moderate Solar Power Generation")

        else:
            st.warning("Low Solar Power Generation")

        # ============================================
        # VISUALIZATION SECTION
        # ============================================

        st.header("📊 Prediction Analysis")

        # --------------------------------------------
        # WEATHER PARAMETER GRAPH
        # --------------------------------------------

        feature_names = [
            "Temperature",
            "Humidity",
            "Pressure",
            "Cloud Cover",
            "Radiation",
            "Wind Speed"
        ]

        feature_values = [
            temperature,
            humidity,
            pressure,
            cloud_cover,
            radiation,
            wind_speed_10m
        ]

        fig, ax = plt.subplots(figsize=(10,5))

        sns.barplot(
            x=feature_names,
            y=feature_values,
            ax=ax
        )

        plt.title("Weather Parameter Analysis")

        st.pyplot(fig)

        # --------------------------------------------
        # POWER DISTRIBUTION GRAPH
        # --------------------------------------------

        st.subheader("⚡ Solar Power Distribution")

        fig, ax = plt.subplots(figsize=(10,5))

        sns.histplot(
            df["generated_power_kw"],
            bins=30,
            kde=True,
            ax=ax
        )

        plt.title("Generated Power Distribution")

        st.pyplot(fig)

        # --------------------------------------------
        # FEATURE IMPORTANCE
        # --------------------------------------------

        st.subheader("🌟 Feature Importance")

        importance = model.feature_importances_

        feature_columns = df.drop(
            "generated_power_kw",
            axis=1
        ).columns

        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": importance
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        fig, ax = plt.subplots(figsize=(12,6))

        sns.barplot(
            x="Importance",
            y="Feature",
            data=importance_df,
            ax=ax
        )

        plt.title("Feature Importance Analysis")

        st.pyplot(fig)

# ============================================
# FOOTER
# ============================================

st.markdown("---")

st.markdown("""
<center>
Developed using Python, Machine Learning & Streamlit
</center>
""", unsafe_allow_html=True)