from pydantic import BaseModel, Field
from typing import List


class PredictRequest(BaseModel):
    state: List[List[List[float]]] = Field(
        ..., description="4x84x84 stacked grayscale frames"
    )


class PredictResponse(BaseModel):
    action: int
