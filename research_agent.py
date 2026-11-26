"""
research_agent.py — Production-grade Enterprise Research Agent Facade
=====================================================================
Modular Clean Architecture:
Decomposed into the `agent` package:
  - `agent.models`: Strongly-typed Pydantic v2 schemas
  - `agent.state`: Memory, change-detection, and persistent SQLite session store
  - `agent.tools`: Search (SerpAPI/DDGS), Deep Web Scraper, FinancialDataTool, and TTL Cache
  - `agent.llm`: LLMEngine with Groq, adaptive strategies, and proactive insights
  - `agent.validators`: Structural and semantic output validator
  - `agent.orchestrator`: Central ResearchAgent orchestrating all research pipelines

This module re-exports all components for full backward compatibility with
existing callers, tests, and Chainlit handlers.
"""
from __future__ import annotations

import logging
import os
from typing import List

from dotenv import load_dotenv

# Re-exports from modular package
from agent.models.plan import AccountPlanSchema, IntentClassificationSchema, SectionUpdateSchema
from agent.state.base import BaseSessionStore
from agent.state.sqlite import SQLiteSessionStore
from agent.state.plan_state import AccountPlanState
from agent.tools.cache import SearchCache
from agent.tools.search import ResearchTool
from agent.tools.finance import FinancialDataTool
from agent.tools.scraper import DeepWebScraper
from agent.llm.engine import LLMEngine, sanitize_input
from agent.llm.proactive import ProactiveInsightEngine
from agent.validators.output_validator import PlanOutputValidator
from agent.orchestrator import ResearchAgent, UPDATABLE_SECTIONS

load_dotenv()

logger = logging.getLogger("research_agent")

REQUIRED_ENV_VARS: List[str] = ["GROQ_API_KEY"]


def validate_environment() -> None:
    """
    Validates required environment variables at startup.
    Raises EnvironmentError immediately so the application fails fast.
    """
    missing = [v for v in REQUIRED_ENV_VARS if not os.getenv(v)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {missing}\n"
            "Copy .env.example to .env and fill in your API keys."
        )


validate_environment()

__all__ = [
    "validate_environment",
    "REQUIRED_ENV_VARS",
    "UPDATABLE_SECTIONS",
    "sanitize_input",
    "AccountPlanState",
    "SQLiteSessionStore",
    "BaseSessionStore",
    "SearchCache",
    "ResearchTool",
    "FinancialDataTool",
    "DeepWebScraper",
    "LLMEngine",
    "ProactiveInsightEngine",
    "PlanOutputValidator",
    "ResearchAgent",
    "AccountPlanSchema",
    "IntentClassificationSchema",
    "SectionUpdateSchema",
]
