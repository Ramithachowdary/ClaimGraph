from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Decision = Literal["REPRESENT_MERCHANT", "REFUND_BUYER", "ESCALATE_HUMAN"]


class Citation(BaseModel):
    id: str
    quote: str = ""


class AdjudicationDecision(BaseModel):
    decision: Decision
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    citations: list[Citation]


class ToolTraceStep(BaseModel):
    step: str
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = 0
    notes: str = ""
