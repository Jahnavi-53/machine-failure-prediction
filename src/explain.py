"""SHAP explanations for the fitted tree pipeline."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def _transform(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    preprocess = pipeline.named_steps["preprocess"]
    return pd.DataFrame(
        preprocess.transform(X),
        columns=preprocess.get_feature_names_out(),
        index=X.index,
    ).astype(float)


def make_explainer(pipeline):
    return shap.TreeExplainer(pipeline.named_steps["model"])


def shap_matrix(explainer, Xt: pd.DataFrame) -> np.ndarray:
    """SHAP values for the failure class, shape (rows, features)."""
    # Pass a plain array: XGBoost rejects "[" in column names such as "Torque [Nm]".
    values = explainer.shap_values(Xt.to_numpy())
    if isinstance(values, list):  # older SHAP: one array per class
        return values[1]
    if values.ndim == 3:  # random forest: (rows, features, classes)
        return values[:, :, 1]
    return values  # XGBoost: log-odds of failure


def global_summary_plot(pipeline, X: pd.DataFrame, path):
    Xt = _transform(pipeline, X)
    values = shap_matrix(make_explainer(pipeline), Xt)
    shap.summary_plot(values, Xt, show=False)
    plt.title("What drives failure predictions (test set)")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def explain_row(pipeline, explainer, row: pd.DataFrame) -> list[dict]:
    """Per-feature contributions for one reading, largest effect first."""
    Xt = _transform(pipeline, row)
    values = shap_matrix(explainer, Xt)[0]
    items = [
        {
            "feature": name,
            "value": row.iloc[0][name] if name == "Type" else float(row.iloc[0][name]),
            "shap_value": float(v),
        }
        for name, v in zip(Xt.columns, values)
    ]
    return sorted(items, key=lambda i: abs(i["shap_value"]), reverse=True)
