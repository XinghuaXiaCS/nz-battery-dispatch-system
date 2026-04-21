from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DecisionResponse(BaseModel):
    timestamp: str
    region: str
    current_price: float
    forecast: dict[str, float]
    decision: dict[str, Any]
    reason_codes: list[str] = Field(default_factory=list)
