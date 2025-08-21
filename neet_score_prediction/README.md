# NEET Score Prediction – Major Project (Python, stdlib-only)

End-to-end NEET score prediction using only the Python standard library (no external dependencies). Includes:
- Data schema and synthetic data generation
- Preprocessing (median imputation, optional scaling)
- Linear Regression (batch gradient descent) model
- Training, evaluation, and CLI prediction

## Quickstart

```bash
# 1) No dependencies needed (stdlib only)
cd /workspace/neet_score_prediction

# 2) Train (uses synthetic data if your dataset is missing)
python3 -m src.train --config config.json

# 3) Evaluate
python3 -m src.evaluate --config config.json

# 4) Predict (CLI, single sample)
python3 -m src.predict --config config.json --features '{
  "study_hours_per_day": 6,
  "months_of_preparation": 10,
  "physics_mock_avg": 160,
  "chemistry_mock_avg": 165,
  "biology_mock_avg": 320,
  "coaching_attendance_pct": 90,
  "previous_board_percentage": 88,
  "sleep_hours": 7,
  "stress_level": 3,
  "internet_hours": 1.5,
  "practice_questions_count": 20000,
  "revision_sessions_per_week": 6
}'

# 5) Batch Predict (from CSV). Input must contain the feature columns (no target).
python3 -m src.predict --config config.json --csv data/neet_infer.csv --out artifacts/preds.csv
```

## Project Structure

```
neet_score_prediction/
├─ config.json                 # Config for data/model/paths
├─ requirements.txt            # Empty (stdlib-only)
├─ README.md                   # This file
├─ src/
│  ├─ __init__.py              # Package marker
│  ├─ data.py                  # Config, data loading, synthetic data generator
│  ├─ model.py                 # Preprocessing + Linear Regression (GD) + IO
│  ├─ train.py                 # Train and export model
│  ├─ evaluate.py              # Evaluate on holdout set
│  └─ predict.py               # CLI for single/batch prediction
├─ data/                       # Your CSV goes here (optional; auto-generated if missing)
└─ artifacts/                  # Saved model and holdout set
```

## Dataset
- Expected CSV columns (header names must match exactly):
  - `study_hours_per_day`, `months_of_preparation`, `physics_mock_avg`, `chemistry_mock_avg`, `biology_mock_avg`,
    `coaching_attendance_pct`, `previous_board_percentage`, `sleep_hours`, `stress_level`, `internet_hours`,
    `practice_questions_count`, `revision_sessions_per_week`, `neet_score` (target)
- If `data/neet.csv` is missing, a synthetic dataset will be generated automatically.

## Notes
- Replace synthetic data with your real dataset in `data/neet.csv` to train on actual data.
- The exported artifact is a JSON file containing feature order, imputation medians, scaler stats, and model weights.