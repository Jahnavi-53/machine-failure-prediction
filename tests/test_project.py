"""Run:  pytest   (train the model first)."""
import pytest
from fastapi.testclient import TestClient

from api.main import SensorReading, app
from src import config
from src.data import load_data, split_data
from src.explain import _transform, shap_matrix
from src.predict import FailurePredictor
from src.train import best_f1_threshold

EXAMPLE = SensorReading.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_dataset_shape():
    df = load_data()
    assert len(df) == 10_000
    assert df[config.TARGET].sum() == 339


def test_split_has_no_leakage():
    X_train, X_test, y_train, y_test = split_data(load_data())
    assert not set(X_train.index) & set(X_test.index)
    assert not set(X_train.columns) & set(config.LEAKY_COLUMNS + config.ID_COLUMNS + [config.TARGET])
    assert abs(y_train.mean() - y_test.mean()) < 0.001


def test_threshold_separates_perfect_scores():
    assert best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.8)


def test_shap_values_add_up_to_model_output():
    predictor = FailurePredictor()
    if predictor.model_name != "xgboost":
        pytest.skip("log-odds additivity check is for XGBoost")
    X = split_data(load_data())[1].head(20)
    Xt = _transform(predictor.pipeline, X)
    totals = shap_matrix(predictor.explainer, Xt).sum(axis=1) + predictor.explainer.expected_value
    margins = predictor.pipeline.named_steps["model"].predict(Xt.to_numpy(), output_margin=True)
    assert totals == pytest.approx(margins, abs=1e-3)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_and_explain_agree(client):
    prediction = client.post("/predict", json=EXAMPLE).json()
    explanation = client.post("/explain", json=EXAMPLE).json()
    assert 0 <= prediction["failure_score"] <= 1
    assert prediction["failure_predicted"] == (prediction["failure_score"] >= prediction["threshold"])
    assert explanation["failure_score"] == pytest.approx(prediction["failure_score"])
    assert len(explanation["explanation"]) == 6


@pytest.mark.parametrize(
    "change", [{"type": "X"}, {"torque_nm": -5}, {"tool_wear_min": "abc"}, {"unknown": 1}]
)
def test_bad_input_is_rejected(client, change):
    assert client.post("/predict", json={**EXAMPLE, **change}).status_code == 422
