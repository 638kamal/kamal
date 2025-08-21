import os
import streamlit as st
import pandas as pd

from src.data import load_config, to_single_row_dataframe
from src.model import load_pipeline


st.set_page_config(page_title="NEET Score Predictor", page_icon="📈", layout="centered")
st.title("NEET Score Predictor")

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")

@st.cache_resource
def _load_artifacts():
	cfg = load_config(CONFIG_PATH)
	model_path = os.path.join(cfg.artifacts_dir, cfg.pipeline_filename)
	if not os.path.exists(model_path):
		st.warning("Model not found. Please run training first.")
		return cfg, None
	pipeline = load_pipeline(model_path)
	return cfg, pipeline

cfg, pipeline = _load_artifacts()

with st.form("neet_form"):
	st.subheader("Enter your details")
	col1, col2 = st.columns(2)
	with col1:
		study_hours_per_day = st.number_input("Study hours per day", 0.0, 16.0, 6.0, 0.5)
		months_of_preparation = st.number_input("Months of preparation", 0, 36, 10, 1)
		physics_mock_avg = st.number_input("Physics mock average (out of 180)", 0.0, 180.0, 140.0, 1.0)
		chemistry_mock_avg = st.number_input("Chemistry mock average (out of 180)", 0.0, 180.0, 145.0, 1.0)
		biology_mock_avg = st.number_input("Biology mock average (out of 360)", 0.0, 360.0, 300.0, 1.0)
	with col2:
		coaching_attendance_pct = st.number_input("Coaching attendance (%)", 0.0, 100.0, 85.0, 1.0)
		previous_board_percentage = st.number_input("Previous board %", 0.0, 100.0, 88.0, 0.5)
		sleep_hours = st.number_input("Sleep hours", 0.0, 16.0, 7.0, 0.5)
		stress_level = st.number_input("Stress level (1-10)", 1, 10, 4, 1)
		internet_hours = st.number_input("Internet hours/day", 0.0, 16.0, 1.5, 0.5)
		practice_questions_count = st.number_input("Practice questions solved", 0, 200000, 20000, 100)
		revision_sessions_per_week = st.number_input("Revision sessions per week", 0, 30, 6, 1)

	submitted = st.form_submit_button("Predict score")

if submitted:
	if pipeline is None:
		st.stop()
	features = {
		"study_hours_per_day": study_hours_per_day,
		"months_of_preparation": months_of_preparation,
		"physics_mock_avg": physics_mock_avg,
		"chemistry_mock_avg": chemistry_mock_avg,
		"biology_mock_avg": biology_mock_avg,
		"coaching_attendance_pct": coaching_attendance_pct,
		"previous_board_percentage": previous_board_percentage,
		"sleep_hours": sleep_hours,
		"stress_level": stress_level,
		"internet_hours": internet_hours,
		"practice_questions_count": practice_questions_count,
		"revision_sessions_per_week": revision_sessions_per_week,
	}
	df = to_single_row_dataframe(features, cfg.feature_columns)
	pred = float(pipeline.predict(df)[0])
	st.success(f"Predicted NEET score: {pred:.2f} / 720")