import json
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class Preprocessor:
	feature_columns: List[str]
	impute_medians: List[float]
	scale_means: List[float]
	scale_stds: List[float]
	scale_enabled: bool


@dataclass
class LinearRegressionGD:
	weights: List[float]
	bias: float


def _column(values_2d: List[List[float]], j: int) -> List[float]:
	return [row[j] for row in values_2d]


def _nan_to_none(x: float) -> float:
	return x


def _is_nan(x: float) -> bool:
	return isinstance(x, float) and math.isnan(x)


def _median(values: List[float]) -> float:
	clean = [v for v in values if not _is_nan(v)]
	if not clean:
		return 0.0
	clean.sort()
	n = len(clean)
	m = n // 2
	if n % 2 == 1:
		return float(clean[m])
	return float((clean[m - 1] + clean[m]) / 2.0)


def _mean(values: List[float]) -> float:
	clean = [v for v in values if not _is_nan(v)]
	if not clean:
		return 0.0
	return float(sum(clean) / len(clean))


def _std(values: List[float], mean_val: float) -> float:
	clean = [v for v in values if not _is_nan(v)]
	n = len(clean)
	if n <= 1:
		return 1.0
	var = sum((v - mean_val) ** 2 for v in clean) / (n - 1)
	return float(math.sqrt(max(var, 1e-12)))


def fit_preprocessor(X: List[List[float]], feature_columns: List[str], scale_enabled: bool, impute_strategy: str = "median") -> Preprocessor:
	n_features = len(feature_columns)
	medians: List[float] = []
	means: List[float] = []
	stds: List[float] = []
	for j in range(n_features):
		col = _column(X, j)
		if impute_strategy == "median":
			med = _median(col)
		else:
			med = _mean([v for v in col if not _is_nan(v)])
		medians.append(med)
		# compute stats on imputed column
		imputed_col = [med if _is_nan(v) else v for v in col]
		m = _mean(imputed_col)
		means.append(m)
		s = _std(imputed_col, m)
		stds.append(s)
	return Preprocessor(feature_columns=list(feature_columns), impute_medians=medians, scale_means=means, scale_stds=stds, scale_enabled=scale_enabled)


def transform(X: List[List[float]], pre: Preprocessor) -> List[List[float]]:
	Xt: List[List[float]] = []
	for row in X:
		out_row: List[float] = []
		for j, val in enumerate(row):
			v = pre.impute_medians[j] if _is_nan(val) else val
			if pre.scale_enabled:
				std = pre.scale_stds[j] if pre.scale_stds[j] != 0 else 1.0
				v = (v - pre.scale_means[j]) / std
			out_row.append(v)
		Xt.append(out_row)
	return Xt


def _dot(a: List[float], b: List[float]) -> float:
	return sum(x * y for x, y in zip(a, b))


def _predict_row(row: List[float], w: List[float], b: float) -> float:
	return _dot(row, w) + b


def train_linear_regression(
		X: List[List[float]],
		y: List[float],
		learning_rate: float = 0.001,
		epochs: int = 800,
		l2: float = 0.0,
	) -> LinearRegressionGD:
	if not X:
		raise ValueError("Empty training data")
	n_samples = len(X)
	n_features = len(X[0])
	w = [0.0] * n_features
	b = 0.0
	for _ in range(max(1, epochs)):
		grad_w = [0.0] * n_features
		grad_b = 0.0
		for i in range(n_samples):
			y_hat = _predict_row(X[i], w, b)
			e = y_hat - y[i]
			grad_b += e
			for j in range(n_features):
				grad_w[j] += e * X[i][j]
		# average and add regularization
		for j in range(n_features):
			grad_w[j] = (2.0 / n_samples) * grad_w[j] + 2.0 * l2 * w[j]
		grad_b = (2.0 / n_samples) * grad_b
		# update
		for j in range(n_features):
			w[j] -= learning_rate * grad_w[j]
		b -= learning_rate * grad_b
	return LinearRegressionGD(weights=w, bias=b)


def predict(X: List[List[float]], model: LinearRegressionGD) -> List[float]:
	return [_predict_row(row, model.weights, model.bias) for row in X]


def save_artifact(path: str, pre: Preprocessor, model: LinearRegressionGD, meta: Dict) -> None:
	artifact = {
		"feature_columns": pre.feature_columns,
		"preprocessor": {
			"impute_medians": pre.impute_medians,
			"scale_means": pre.scale_means,
			"scale_stds": pre.scale_stds,
			"scale_enabled": pre.scale_enabled
		},
		"model": {
			"weights": model.weights,
			"bias": model.bias
		},
		"meta": meta,
	}
	with open(path, "w", encoding="utf-8") as f:
		json.dump(artifact, f)


def load_artifact(path: str) -> Tuple[Preprocessor, LinearRegressionGD, Dict]:
	with open(path, "r", encoding="utf-8") as f:
		obj = json.load(f)
	pre = Preprocessor(
		feature_columns=list(obj["feature_columns"]),
		impute_medians=list(obj["preprocessor"]["impute_medians"]),
		scale_means=list(obj["preprocessor"]["scale_means"]),
		scale_stds=list(obj["preprocessor"]["scale_stds"]),
		scale_enabled=bool(obj["preprocessor"]["scale_enabled"]),
	)
	model = LinearRegressionGD(weights=list(obj["model"]["weights"]), bias=float(obj["model"]["bias"]))
	meta = dict(obj.get("meta", {}))
	return pre, model, meta