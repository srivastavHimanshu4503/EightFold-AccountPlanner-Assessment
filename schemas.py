"""
schemas.py — Pydantic v2 Models for Account Plan and Intent Classification
========================================================================
Provides strict typing, runtime schema validation, and serialization
for the Enterprise Research Agent.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, ConfigDict


class IntentClassificationSchema(BaseModel):
    """Schema for LLM semantic routing outputs."""
    intent: str
    company_name: Optional[str] = None
    goal: Optional[str] = None
    sections_to_update: List[str] = Field(default_factory=list)
    compare_targets: List[str] = Field(default_factory=list)

    @field_validator("intent")
    @classmethod
    def normalize_intent(cls, v: str) -> str:
        return (v or "CURRENT_COMPANY").strip().upper()


class AccountPlanSchema(BaseModel):
    """
    Strongly-typed schema for the Enterprise Account Plan.
    Guarantees structural validity and standard defaults.
    """
    company_name: str = "Not Yet Provided"
    user_goal: str = "Not Yet Provided"
    company_overview: str = "Unknown"
    financial_snapshot: str = "Unknown"
    market_revenue: str = "Unknown"
    competitors: List[str] = Field(default_factory=list)
    key_executives: List[str] = Field(default_factory=list)
    strategic_priorities: List[str] = Field(default_factory=list)
    pain_points: List[str] = Field(default_factory=list)
    value_proposition: str = "Unknown"
    action_plan: List[str] = Field(default_factory=list)
    data_confidence: Dict[str, str] = Field(default_factory=dict)
    data_warnings: List[str] = Field(default_factory=list)
    source_references: List[str] = Field(default_factory=list)

    @field_validator("competitors", "key_executives", "strategic_priorities", "pain_points", "action_plan", mode="before")
    @classmethod
    def ensure_string_list(cls, v: Any) -> List[str]:
        if isinstance(v, list):
            return [str(item).strip() for item in v if item]
        if isinstance(v, str) and v.strip() and v.strip() != "Unknown":
            return [v.strip()]
        return []

    def to_dict(self) -> Dict[str, Any]:
        """Dumps validated model into standard dictionary."""
        return self.model_dump()

    @classmethod
    def create_default(cls) -> AccountPlanSchema:
        """Instantiates default skeleton."""
        return cls()


class SectionUpdateSchema(BaseModel):
    """Schema for single-section extraction output."""
    model_config = ConfigDict(extra="allow")
    data_confidence: Dict[str, str] = Field(default_factory=dict)
