"""Paths and constants shared by training and serving."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS_DIR = ROOT / "reports"
MLFLOW_DB = ROOT / "mlflow.db"

SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5

TARGET = "Machine failure"
CATEGORICAL = ["Type"]
NUMERIC = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURES = CATEGORICAL + NUMERIC

# Failure-mode flags are only known AFTER a failure and define the target,
# so using them as inputs would be target leakage. IDs carry no sensor signal.
LEAKY_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLUMNS = ["UDI", "Product ID"]
