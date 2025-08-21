import csv
import json
import os
import random
import math
from dataclasses import dataclass
from statistics import median
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ProjectConfig:
	data_csv: str
	artifacts_dir: str
	pipeline_filename: str
	target: str
	feature_columns: List[str]
	test_size: float
	random_state: int
	scale_numeric: bool
	impute_strategy: str


def load_config(config_path: str) -> ProjectConfig:
	with open(config_path, "r", encoding="utf-8") as f:
		cfg = json.load(f)

	return ProjectConfig(
		data_csv=cfg["paths"]["data_csv"],
		artifacts_dir=cfg["paths"]["artifacts_dir"],
		pipeline_filename=cfg["paths"]["pipeline_filename"],
		target=cfg["schema"]["target"],
		feature_columns=list(cfg["schema"]["features"]),
		test_size=float(cfg["split"]["test_size"]),
		random_state=int(cfg["split"].get("random_state", 42)),
		scale_numeric=bool(cfg["preprocessing"].get("scale_numeric", True)),
		impute_strategy=str(cfg["preprocessing"].get("impute_strategy", "median")),
	)


def ensure_directories_exist(paths: List[str]) -> None:
	for path in paths:
		os.makedirs(path, exist_ok=True)


def validate_dataframe_schema(rows: List[Dict[str, str]], feature_columns: List[str], target: str, require_target: bool) -> None:
	if not rows:
		raise ValueError("Dataset is empty")
	columns = set(rows[0].keys())
	expected = set(feature_columns + ([target] if require_target else []))
	missing = expected - columns
	if missing:
		raise ValueError(f"Dataset missing expected columns: {sorted(missing)}")


def read_csv_rows(csv_path: str) -> List[Dict[str, str]]:
	with open(csv_path, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		return [dict(row) for row in reader]


def write_csv_rows(csv_path: str, rows: List[Dict[str, str]]) -> None:
	if not rows:
		raise ValueError("No rows to write")
	os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
	with open(csv_path, "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		writer.writerows(rows)


def to_float_or_nan(value: str) -> float:
	try:
		return float(value)
	except Exception:
		return float("nan")


def load_dataset(csv_path: str, feature_columns: List[str], target: str) -> Tuple[List[List[float]], List[float]]:
	rows = read_csv_rows(csv_path)
	validate_dataframe_schema(rows, feature_columns, target, require_target=True)
	X: List[List[float]] = []
	y: List[float] = []
	for row in rows:
		X.append([to_float_or_nan(row.get(col, "")) for col in feature_columns])
		y.append(to_float_or_nan(row.get(target, "")))
	return X, y


def generate_uniform(a: float, b: float) -> float:
	return random.uniform(a, b)


def generate_normal(mu: float, sigma: float) -> float:
	u1 = max(1e-12, random.random())
	u2 = random.random()
	z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
	return mu + sigma * z0


def clip(value: float, lo: float, hi: float) -> float:
	return max(lo, min(hi, value))


def generate_synthetic_dataset(num_rows: int, output_csv_path: str, seed: int = 42) -> None:
	random.seed(seed)
	rows: List[Dict[str, str]] = []
	for _ in range(num_rows):
		study_hours_per_day = generate_uniform(0.5, 12.0)
		months_of_preparation = int(generate_uniform(1, 24))
		physics_mock_avg = clip(generate_normal(150, 40), 0, 180)
		chemistry_mock_avg = clip(generate_normal(150, 40), 0, 180)
		biology_mock_avg = clip(generate_normal(300, 70), 0, 360)
		coaching_attendance_pct = clip(generate_normal(80, 15), 0, 100)
		previous_board_percentage = clip(generate_normal(85, 8), 50, 100)
		sleep_hours = clip(generate_normal(7, 1.5), 3, 10)
		stress_level = int(generate_uniform(1, 10))
		internet_hours = generate_uniform(0, 6)
		practice_questions_count = int(generate_uniform(5000, 60000))
		revision_sessions_per_week = int(generate_uniform(0, 14))

		raw_score = (
			0.9 * physics_mock_avg
			+ 0.95 * chemistry_mock_avg
			+ 0.9 * (biology_mock_avg * (720.0 / 360.0) / 2.0)
			+ 4.0 * study_hours_per_day
			+ 1.5 * months_of_preparation
			+ 1.2 * (coaching_attendance_pct / 100.0) * 100.0
			+ 1.0 * (previous_board_percentage - 50.0)
			+ 2.0 * revision_sessions_per_week
			+ 0.002 * practice_questions_count
			- 3.0 * max(0.0, internet_hours - 1.5)
			- 6.0 * max(0, stress_level - 5)
			+ 5.0 * (sleep_hours - 6.5)
		)
		noise = generate_normal(0.0, 40.0)
		neet_score = clip(raw_score + noise, 0, 720)

		row = {
			"study_hours_per_day": f"{study_hours_per_day}",
			"months_of_preparation": f"{months_of_preparation}",
			"physics_mock_avg": f"{physics_mock_avg}",
			"chemistry_mock_avg": f"{chemistry_mock_avg}",
			"biology_mock_avg": f"{biology_mock_avg}",
			"coaching_attendance_pct": f"{coaching_attendance_pct}",
			"previous_board_percentage": f"{previous_board_percentage}",
			"sleep_hours": f"{sleep_hours}",
			"stress_level": f"{stress_level}",
			"internet_hours": f"{internet_hours}",
			"practice_questions_count": f"{practice_questions_count}",
			"revision_sessions_per_week": f"{revision_sessions_per_week}",
			"neet_score": f"{neet_score}",
		}
		rows.append(row)

	write_csv_rows(output_csv_path, rows)


def to_single_row_dataframe(features: Dict[str, float], feature_columns: List[str]) -> List[List[float]]:
	row = [float(features.get(col, float("nan"))) for col in feature_columns]
	return [row]