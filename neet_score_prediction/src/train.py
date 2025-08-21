import argparse
import json
import os
import random
from typing import List

from .data import (
	ProjectConfig,
	ensure_directories_exist,
	generate_synthetic_dataset,
	load_config,
	load_dataset,
)
from .model import fit_preprocessor, transform, train_linear_regression, save_artifact


def split_train_test(X: List[List[float]], y: List[float], test_size: float, seed: int):
	random.seed(seed)
	indices = list(range(len(X)))
	random.shuffle(indices)
	cut = int((1.0 - test_size) * len(indices))
	train_idx = indices[:cut]
	test_idx = indices[cut:]
	X_train = [X[i] for i in train_idx]
	y_train = [y[i] for i in train_idx]
	X_test = [X[i] for i in test_idx]
	y_test = [y[i] for i in test_idx]
	return X_train, X_test, y_train, y_test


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


def train(config_path: str) -> None:
	cfg: ProjectConfig = load_config(config_path)
	ensure_directories_exist([os.path.dirname(cfg.data_csv) or ".", cfg.artifacts_dir])

	if not os.path.exists(cfg.data_csv):
		print(f"[info] dataset not found at {cfg.data_csv}. Generating synthetic dataset...")
		generate_synthetic_dataset(num_rows=3000, output_csv_path=cfg.data_csv, seed=cfg.random_state)

	X, y = load_dataset(cfg.data_csv, cfg.feature_columns, cfg.target)
	X_train, X_test, y_train, y_test = split_train_test(X, y, cfg.test_size, cfg.random_state)

	pre = fit_preprocessor(X_train, cfg.feature_columns, scale_enabled=cfg.scale_numeric, impute_strategy=cfg.impute_strategy)
	X_train_p = transform(X_train, pre)
	X_test_p = transform(X_test, pre)

	print("[info] fitting linear regression (GD)...")
	model = train_linear_regression(X_train_p, y_train, learning_rate=0.001, epochs=800, l2=0.0)

	from .model import predict as predict_model
	y_pred = predict_model(X_test_p, model)
	print(f"MAE: {mae(y_test, y_pred):.2f} | RMSE: {rmse(y_test, y_pred):.2f} | R2: {r2_score(y_test, y_pred):.3f}")

	artifact_path = os.path.join(cfg.artifacts_dir, cfg.pipeline_filename)
	save_artifact(
		artifact_path,
		pre,
		model,
		meta={"model_type": "LinearRegressionGD", "features": cfg.feature_columns},
	)
	print(f"[info] saved model to {artifact_path}")

	# Save holdout for evaluation
	holdout_rows = []
	for row, target in zip(X_test, y_test):
		obj = {col: str(val) for col, val in zip(cfg.feature_columns, row)}
		obj[cfg.target] = str(target)
		holdout_rows.append(obj)
	holdout_path = os.path.join(cfg.artifacts_dir, "test.csv")
	from .data import write_csv_rows
	write_csv_rows(holdout_path, holdout_rows)
	print(f"[info] saved holdout set to {holdout_path}")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--config", required=True)
	args = parser.parse_args()
	train(args.config)


if __name__ == "__main__":
	main()