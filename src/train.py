"""Train, compare, threshold, evaluate, explain and track the models.

Run from the project root:  python -m src.train

Leakage rules followed here:
  1. The test set is split off first and used once, for the final report.
  2. Preprocessing lives inside the sklearn Pipeline, so it is fitted per fold.
  3. The model is chosen by cross-validation on the training set only.
  4. The decision threshold comes from out-of-fold training predictions.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from src import config
from src.data import load_data, split_data
from src.explain import global_summary_plot


def build_pipeline(model, scale: bool) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("type", OrdinalEncoder(categories=[["L", "M", "H"]]), config.CATEGORICAL),
            ("num", StandardScaler() if scale else "passthrough", config.NUMERIC),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def candidate_models(y_train) -> dict:
    # Negatives per positive, used to up-weight the rare failure class.
    imbalance = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=2000), scale=True
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=config.SEED,
                n_jobs=-1,
            ),
            scale=False,
        ),
        "xgboost": build_pipeline(
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=imbalance,
                eval_metric="aucpr",
                random_state=config.SEED,
                n_jobs=1,
            ),
            scale=False,
        ),
    }


def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # The last precision/recall point has no threshold, so drop it.
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def cross_validate_model(pipeline, X, y):
    """Per-fold PR-AUC/ROC-AUC plus out-of-fold probabilities."""
    cv = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED)
    oof = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    pr = [average_precision_score(y.iloc[i], oof[i]) for _, i in cv.split(X, y)]
    roc = [roc_auc_score(y.iloc[i], oof[i]) for _, i in cv.split(X, y)]
    scores = {
        "cv_pr_auc_mean": float(np.mean(pr)),
        "cv_pr_auc_std": float(np.std(pr)),
        "cv_roc_auc_mean": float(np.mean(roc)),
    }
    return scores, oof


def save_plots(y_test, proba, threshold):
    pred = (proba >= threshold).astype(int)
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred), display_labels=["No failure", "Failure"]
    ).plot(cmap="Blues", colorbar=False)
    plt.title("Test set confusion matrix")
    plt.tight_layout()
    plt.savefig(config.REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    PrecisionRecallDisplay.from_predictions(y_test, proba, name="Selected model")
    plt.title("Test set precision-recall curve")
    plt.tight_layout()
    plt.savefig(config.REPORTS_DIR / "precision_recall_curve.png", dpi=150)
    plt.close()


def main():
    config.REPORTS_DIR.mkdir(exist_ok=True)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Rows: {len(df)}  failure rate: {df[config.TARGET].mean():.2%}")
    print(f"Train: {len(X_train)} ({y_train.sum()} failures)  "
          f"Test: {len(X_test)} ({y_test.sum()} failures)\n")

    mlflow.set_tracking_uri(f"sqlite:///{config.MLFLOW_DB.as_posix()}")
    mlflow.set_experiment("machine-failure-prediction")

    results, fitted = {}, {}
    for name, pipeline in candidate_models(y_train).items():
        scores, oof = cross_validate_model(pipeline, X_train, y_train)
        threshold = best_f1_threshold(y_train, oof)
        oof_metrics = metrics_at(y_train, oof, threshold)
        results[name] = {
            **scores,
            "threshold": threshold,
            "oof_precision": oof_metrics["precision"],
            "oof_recall": oof_metrics["recall"],
            "oof_f1": oof_metrics["f1"],
        }
        fitted[name] = pipeline
        with mlflow.start_run(run_name=name):
            mlflow.log_params(pipeline.named_steps["model"].get_params())
            mlflow.log_metrics(results[name])

    comparison = pd.DataFrame(results).T.sort_values("cv_pr_auc_mean", ascending=False)
    comparison.to_csv(config.REPORTS_DIR / "cv_comparison.csv", index_label="model")
    print("5-fold cross-validation on the training set:")
    print(comparison.round(3).to_string(), "\n")

    # Model selection uses CV only. The test set has not been touched yet.
    best_name = comparison.index[0]
    best = fitted[best_name].fit(X_train, y_train)
    threshold = results[best_name]["threshold"]

    proba = best.predict_proba(X_test)[:, 1]
    test_metrics = metrics_at(y_test, proba, threshold)
    tn, fp, fn, tp = confusion_matrix(y_test, proba >= threshold).ravel()
    report = {
        "model": best_name,
        "threshold": threshold,
        "test": test_metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_train": len(X_train),
        "n_test": len(X_test),
        "seed": config.SEED,
    }
    (config.REPORTS_DIR / "test_metrics.json").write_text(json.dumps(report, indent=2))
    save_plots(y_test, proba, threshold)
    global_summary_plot(best, X_test, config.REPORTS_DIR / "shap_summary.png")

    joblib.dump({"pipeline": best, **report}, config.MODEL_PATH)

    with mlflow.start_run(run_name=f"final_{best_name}"):
        mlflow.log_params({"model": best_name, "threshold": threshold, "seed": config.SEED})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifacts(str(config.REPORTS_DIR))
        mlflow.sklearn.log_model(best, name="model", serialization_format="cloudpickle")

    print(f"Selected model: {best_name}   threshold: {threshold:.3f}")
    print("Held-out test results:")
    for key, value in test_metrics.items():
        print(f"  {key:10s} {value:.4f}")
    print(f"  caught {tp}/{tp + fn} failures with {fp} false alarms")


if __name__ == "__main__":
    main()
