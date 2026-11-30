"""Inference service used by both the API and the dashboard."""
import joblib
import pandas as pd

from src import config
from src.explain import explain_row, make_explainer


class FailurePredictor:
    def __init__(self, path=config.MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"No model at {path}. Train it first: python -m src.train"
            )
        # joblib files can run code when loaded: only load models you trained.
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.threshold = bundle["threshold"]
        self.model_name = bundle["model"]
        self.test_metrics = bundle["test"]
        self.explainer = make_explainer(self.pipeline)

    def predict(self, reading: dict, top_k: int | None = None) -> dict:
        """`reading` uses the dataset column names. Set top_k to add SHAP reasons."""
        row = pd.DataFrame([reading], columns=config.FEATURES)
        score = float(self.pipeline.predict_proba(row)[0, 1])
        result = {
            "failure_score": score,
            "threshold": self.threshold,
            "failure_predicted": score >= self.threshold,
        }
        if top_k:
            result["explanation"] = explain_row(self.pipeline, self.explainer, row)[:top_k]
        return result
