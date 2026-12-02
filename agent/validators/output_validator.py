"""
agent.validators.output_validator — Structural and Semantic Validator for LLM Outputs
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple


class PlanOutputValidator:
    """Lightweight structural validator for LLM-generated plan output."""

    VAGUE_PHRASES: frozenset = frozenset({
        "not available", "n/a", "unknown", "to be determined",
        "contact the company", "see website", "various", "multiple",
        "no information", "not provided", "not applicable",
        "varies by region", "depends on the company", "please consult",
        "subject to change", "information not available", "data not available",
        "cannot be determined", "not publicly disclosed", "not publicly available",
        "check the official website", "refer to their website",
        "consult official sources", "beyond my knowledge",
        "not in the search results", "no data found",
    })

    @classmethod
    def validate(
        cls,
        parsed: Dict[str, Any],
        section_key: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], List[str]]:
        issues: List[str] = []
        keys_to_check = (
            [section_key]
            if section_key
            else ["company_overview", "financial_snapshot", "competitors",
                  "key_executives", "pain_points"]
        )

        for key in keys_to_check:
            value = parsed.get(key)
            if value is None:
                continue
            issue = cls._check_value(key, value)
            if issue:
                issues.append(issue)

        return parsed, issues

    @classmethod
    def _check_value(cls, key: str, value: Any) -> Optional[str]:
        if isinstance(value, list):
            if not value:
                return f"'{key}' is an empty list"
            non_vague = [item for item in value if not cls._is_vague(str(item))]
            if not non_vague:
                return f"'{key}' list contains only vague/generic items"
            return None

        if isinstance(value, str):
            if not value.strip() or value.strip() in ("Unknown", ""):
                return f"'{key}' is empty or Unknown"
            if cls._is_vague(value):
                return f"'{key}' contains only vague/generic content"
            return None

        return None

    @classmethod
    def _is_vague(cls, text: str) -> bool:
        normalized = text.strip().lower()
        if len(normalized) < 8:
            return True
        if normalized in cls.VAGUE_PHRASES:
            return True
        return any(phrase in normalized for phrase in cls.VAGUE_PHRASES)
