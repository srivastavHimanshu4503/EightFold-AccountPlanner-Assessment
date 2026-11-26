"""
agent.llm.proactive — Proactive Insight Engine
"""
from __future__ import annotations
import logging
from typing import Dict, List, Optional

logger = logging.getLogger("proactive_engine")


class ProactiveInsightEngine:
    """Lightweight post-pipeline analyzer that surfaces proactive improvement suggestions."""

    CRITICAL_SECTIONS = {"financial_snapshot", "pain_points", "value_proposition"}

    @staticmethod
    def generate_suggestions(
        confidence_map: Dict[str, str],
        failed_sections: Optional[List[str]] = None,
    ) -> List[str]:
        failed_sections = failed_sections or []
        low_sections = [
            s for s, v in confidence_map.items()
            if isinstance(v, str) and v.upper().startswith("LOW")
        ]
        has_low_financial = any(
            s in low_sections for s in ("financial_snapshot", "market_revenue")
        )
        missing_critical = [
            s for s in ProactiveInsightEngine.CRITICAL_SECTIONS
            if s in failed_sections or s in low_sections
        ]

        suggestions: List[str] = []

        if low_sections:
            suggestions.append(
                "⚠️ Some sections have low confidence. "
                "Would you like me to improve them? "
                f"*(Affected: {', '.join(s.replace('_', ' ') for s in low_sections)})*"
            )

        if has_low_financial and not low_sections:
            suggestions.append(
                "💰 Want me to refine financial data with a deeper search? "
                "*(Type: 'Refresh financial snapshot')*"
            )

        if missing_critical:
            suggestions.append(
                "📋 Critical sections may need attention: "
                + ", ".join(f"**{s.replace('_', ' ')}**" for s in missing_critical)
                + ". *(Type 'Update [section name]' to retry)*"
            )

        return suggestions
