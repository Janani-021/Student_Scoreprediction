import streamlit as st
import numpy as np
import pandas as pd
import joblib
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Load trained model
model_path = Path(__file__).resolve().parent / "best_model.pkl"
model = joblib.load(model_path)

st.title("Student Exam Score Prediction")

# User inputs
age = st.slider("Age", 10, 30, 18)

study_hours = st.slider("Study Hours Per Day", 0.0, 12.0, 2.0)

social_media = st.slider("Social Media Hours", 0.0, 12.0, 2.0)

netflix = st.slider("Netflix Hours", 0.0, 12.0, 1.0)

attendance = st.slider("Attendance Percentage", 0.0, 100.0, 80.0)

sleep_hours = st.slider("Sleep Hours Per Night", 0.0, 12.0, 7.0)

exercise = st.slider("Exercise Frequency", 0, 7, 3)

mental_health = st.slider("Mental Health Rating (1-10)", 1, 10, 5)

# Features in the same order used during training
features = [
    "age",
    "study_hours_per_day",
    "social_media_hours",
    "netflix_hours",
    "attendance_percentage",
    "sleep_hours",
    "exercise_frequency",
    "mental_health_rating"
]

if st.button("Predict Score"):

    input_data = pd.DataFrame([[
        age,
        study_hours,
        social_media,
        netflix,
        attendance,
        sleep_hours,
        exercise,
        mental_health
    ]], columns=features)

    prediction = model.predict(input_data)[0]

    prediction = max(0, min(prediction, 100))

    st.success(f"Predicted Exam Score: {prediction:.2f}")