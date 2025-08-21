import argparse
import json
import os
from typing import Any, Dict, List

from .data import ProjectConfig, load_config, read_csv_rows, validate_dataframe_schema
from .model import load_artifact, transform


def predict_cli(config_path: str, features_json: str = None, csv_path: str = None, out_path: str = None) -> None:
	cfg: ProjectConfig = load_config(config_path)
	artifact_path = os.path.join(cfg.artifacts_dir, cfg.pipeline_filename)
	if not os.path.exists(artifact_path):
		raise FileNotFoundError(f"Model artifact not found at {artifact_path}. Run train.py first.")

	pre, model, _ = load_artifact(artifact_path)

	if features_json:
		features: Dict[str, Any] = json.loads(features_json)
		X = [[float(features.get(col, float("nan"))) for col in cfg.feature_columns]]
		X_p = transform(X, pre)
		from .model import predict as predict_model
		pred = float(predict_model(X_p, model)[0])
		print(f"prediction: {pred:.2f}")
		return

	if csv_path:
		rows = read_csv_rows(csv_path)
		validate_dataframe_schema(rows, cfg.feature_columns, cfg.target, require_target=False)
		X = [[float(row.get(col, float("nan"))) for col in cfg.feature_columns] for row in rows]
		X_p = transform(X, pre)
		from .model import predict as predict_model
		preds = predict_model(X_p, model)
		out_rows: List[Dict[str, str]] = []
		for row, p in zip(rows, preds):
			obj = dict(row)
			obj["predicted_neet_score"] = f"{float(p):.2f}"
			out_rows.append(obj)
		if out_path:
			from .data import write_csv_rows
			write_csv_rows(out_path, out_rows)
			print(f"saved predictions to {out_path}")
		else:
			print(json.dumps(out_rows[:10], indent=2))
		return

	raise ValueError("Provide either --features JSON or --csv path.")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--config", required=True)
	parser.add_argument("--features", help="JSON string of features", default=None)
	parser.add_argument("--csv", help="CSV path for batch prediction", default=None)
	parser.add_argument("--out", help="Optional output CSV path", default=None)
	args = parser.parse_args()
	predict_cli(args.config, args.features, args.csv, args.out)


if __name__ == "__main__":
	main()