from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class TrainRequest(BaseModel):
    dataset_id: str
    target_column: str
    feature_columns: list[str] = Field(min_length=1)
    task: Literal["classification", "regression"]
    algorithm: str
    test_size: float = Field(default=0.2, ge=0.2, le=0.3)

    @field_validator("feature_columns")
    @classmethod
    def unique_features(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Feature columns must be unique.")
        return value


class PredictionRequest(BaseModel):
    model_id: str
    values: dict[str, Any]
