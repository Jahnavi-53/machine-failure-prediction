# Machine Failure Prediction System

Predicts machine failure from sensor readings, explains each prediction with SHAP,
tracks experiments with MLflow, and serves the model through FastAPI and Streamlit.

## Run it (Windows PowerShell, Python 3.12 or 3.13)

Open this folder in VS Code, then in the terminal:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.train                    # train first (creates models/model.joblib)
pytest                                 # 10 tests

uvicorn api.main:app --reload          # API docs: http://127.0.0.1:8000/docs
streamlit run app/dashboard.py         # in a second terminal: http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

If activation is blocked, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.
On macOS/Linux, activate with `source .venv/bin/activate`.


## Data

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601)
(S. Matzka, 2020, UCI Machine Learning Repository, CC BY 4.0).
10,000 **synthetic** records, 339 failures (3.39%).

Inputs: product type, air temperature, process temperature, rotational speed, torque,
tool wear. Dropped: `UDI` and `Product ID` (identifiers) and `TWF`, `HDF`, `PWF`,
`OSF`, `RNF` (failure-mode flags, which reveal the answer).

## Method

1. Stratified 80/20 split (seed 42): 8,000 train, 2,000 test with 68 failures.
2. Logistic Regression, Random Forest and XGBoost, each with class weighting,
   preprocessing inside an sklearn `Pipeline`.
3. 5-fold stratified cross-validation on the training set; model chosen by PR-AUC.
4. Threshold chosen to maximise F1 on out-of-fold training predictions.
5. One final evaluation on the test set.

Hyperparameters are fixed in `src/train.py`; no hyperparameter search was run.

## Results

Cross-validation (training set):

| Model | PR-AUC (mean ± std) | ROC-AUC |
|---|---|---|
| XGBoost | 0.747 ± 0.041 | 0.974 |
| Random Forest | 0.743 ± 0.045 | 0.973 |
| Logistic Regression | 0.443 ± 0.027 | 0.897 |

XGBoost on the held-out test set (threshold 0.765):

| Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| 75.4% | 76.5% | 0.759 | 0.806 | 0.974 |

It catches 52 of 68 failures, misses 16, and raises 17 false alarms.

## Project layout

```
src/config.py    paths, columns, seed
src/data.py      loading, validation, split
src/train.py     comparison, threshold, evaluation, MLflow
src/explain.py   SHAP
src/predict.py   inference shared by API and dashboard
api/main.py      FastAPI: /health, /predict, /explain
app/dashboard.py Streamlit
tests/           pytest
reports/         metrics and plots from the last training run
```

The dashboard loads the model directly, so it does not need the API to be running.

## Limitations

- The data is synthetic, so results say nothing about a real factory.
- Only 68 test failures: one failure changes recall by about 1.5 points.
- XGBoost and Random Forest are within cross-validation noise of each other.
- The failure score is not a calibrated probability (class weighting distorts it).
- No time dimension: it classifies a single reading and does not forecast
  how long until failure.
- Possible next step: features such as power (torque × speed) and temperature
  difference, judged by cross-validation. The test set has now been seen, so it
  should not be used to choose between further versions.


