"""FastAPI service.  Run:  uvicorn api.main:app --reload"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.predict import FailurePredictor


class SensorReading(BaseModel):
    """One machine reading. Limits reject physically implausible input."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "type": "L",
                "air_temperature_k": 302.0,
                "process_temperature_k": 310.2,
                "rotational_speed_rpm": 1320,
                "torque_nm": 62.5,
                "tool_wear_min": 210,
            }
        },
    )

    type: Literal["L", "M", "H"] = Field(description="Product quality variant")
    air_temperature_k: float = Field(ge=250, le=350)
    process_temperature_k: float = Field(ge=250, le=360)
    rotational_speed_rpm: float = Field(ge=0, le=5000)
    torque_nm: float = Field(ge=0, le=150)
    tool_wear_min: float = Field(ge=0, le=500)

    def to_row(self) -> dict:
        return {
            "Type": self.type,
            "Air temperature [K]": self.air_temperature_k,
            "Process temperature [K]": self.process_temperature_k,
            "Rotational speed [rpm]": self.rotational_speed_rpm,
            "Torque [Nm]": self.torque_nm,
            "Tool wear [min]": self.tool_wear_min,
        }


class Prediction(BaseModel):
    failure_score: float = Field(description="Model score from 0 to 1, not calibrated")
    threshold: float
    failure_predicted: bool


class Contribution(BaseModel):
    feature: str
    value: float | str
    shap_value: float = Field(description="Positive pushes towards failure (log-odds)")


class Explanation(Prediction):
    explanation: list[Contribution]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = FailurePredictor()  # load once at startup
    yield


app = FastAPI(title="Machine Failure Prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor
    return {"status": "ok", "model": predictor.model_name, "test_metrics": predictor.test_metrics}


@app.post("/predict", response_model=Prediction)
def predict(reading: SensorReading, request: Request):
    return request.app.state.predictor.predict(reading.to_row())


@app.post("/explain", response_model=Explanation)
def explain(reading: SensorReading, request: Request):
    return request.app.state.predictor.predict(reading.to_row(), top_k=6)
