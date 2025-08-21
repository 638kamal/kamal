import argparse
import os
from typing import List

from .data import ProjectConfig, load_config, read_csv_rows, validate_dataframe_schema
from .model import load_artifact, transform


def mae(y_true: List[float], y_pred: List[float]) -> float:
	return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


def rmse(y_true: List[float], y_pred: List[float]) -> float:
	return (sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / max(1, len(y_true))) ** 0.5


def r2_score(y_true: List[float], y_pred: List[float]) -> float:
	mean_y = sum(y_true) / max(1, len(y_true))
	ss_tot = sum((a - mean_y) ** 2 for a in y_true)
	ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
	if ss_tot == 0:
		return 0.0
	return 1.0 - ss_res / ss_tot


def evaluate(config_path: str) -> None:
	cfg: ProjectConfig = load_config(config_path)
	artifact_path = os.path.join(cfg.artifacts_dir, cfg.pipeline_filename)
	if not os.path.exists(artifact_path):
		raise FileNotFoundError(f"Model artifact not found at {artifact_path}. Run train.py first.")

	pre, model, _ = load_artifact(artifact_path)
	test_path = os.path.join(cfg.artifacts_dir, "test.csv")
	if not os.path.exists(test_path):
		raise FileNotFoundError(f"Holdout set not found at {test_path}. Run train.py first.")

	rows = read_csv_rows(test_path)
	validate_dataframe_schema(rows, cfg.feature_columns, cfg.target, require_target=True)

	X = [[float(row[col]) for col in cfg.feature_columns] for row in rows]
	y = [float(row[cfg.target]) for row in rows]

	X_p = transform(X, pre)
	from .model import predict as predict_model
	y_pred = predict_model(X_p, model)

	print(f"MAE: {mae(y, y_pred):.2f}")
	print(f"RMSE: {rmse(y, y_pred):.2f}")
	print(f"R2: {r2_score(y, y_pred):.3f}")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--config", required=True)
	args = parser.parse_args()
	evaluate(args.config)


if __name__ == "__main__":
	main()