"""
agent.orchestrator — Central ResearchAgent Orchestrator
======================================================
Manages semantic routing, state transitions, concurrent pipelines,
multi-turn conversation memory, and 5-level recovery.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from agent.state.plan_state import AccountPlanState
from agent.state.base import BaseSessionStore
from agent.tools.search import ResearchTool
from agent.tools.finance import FinancialDataTool
from agent.tools.scraper import DeepWebScraper
from agent.llm.engine import LLMEngine, sanitize_input
from agent.llm.proactive import ProactiveInsightEngine
from agent.validators.output_validator import PlanOutputValidator

logger = logging.getLogger("agent_orchestrator")

UPDATABLE_SECTIONS: frozenset = frozenset({
    "company_overview", "financial_snapshot", "market_revenue", "competitors",
    "key_executives", "strategic_priorities", "pain_points",
    "value_proposition", "action_plan",
})


class ResearchAgent:
    """
    Top-level orchestrator. Manages research pipelines, multi-turn memory,
    and state transitions for a user session.
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        store: Optional[BaseSessionStore] = None,
    ) -> None:
        self.state = AccountPlanState(session_id=session_id, store=store)
        self.tool = ResearchTool()
        self.llm = LLMEngine()
        self._progress_cb: Optional[Any] = None

    def set_progress_callback(self, cb: Any) -> None:
        self._progress_cb = cb

    async def _emit_progress(self, label: str) -> None:
        if self._progress_cb is not None:
            try:
                await self._progress_cb(label)
            except Exception as exc:
                logger.warning("_emit_progress callback raised: %s", exc)

    async def process_user_input(self, user_input: str) -> Dict[str, Any]:
        current_company = self.state.plan.get("company_name", "Not Yet Provided")
        safe_input = sanitize_input(user_input)

        # Log user query into multi-turn conversation memory
        self.state.add_message_to_history("user", user_input)

        # Consume pending conflicts first
        if self.state.open_questions:
            result = await self._pipeline_conflict_resolution(safe_input)
            if result.get("content"):
                self.state.add_message_to_history("assistant", result["content"])
            return result

        # Classify intent
        router = await self.llm.async_classify_intent(safe_input, current_company)
        intent = router.get("intent", "CURRENT_COMPANY")
        extracted_company = router.get("company_name")
        user_goal = router.get("goal")
        sections_to_update = [
            s for s in router.get("sections_to_update", []) if s in UPDATABLE_SECTIONS
        ]
        compare_targets = router.get("compare_targets", [])

        logger.info("Intent: %s | Company: %s | Goal: %s", intent, extracted_company, user_goal)

        if intent == "CONFUSED_USER":
            return self._static_response("confused")

        if intent == "GENERAL_QUESTION":
            return self._static_response("general", current_company)

        if intent == "EDGE_CASE_USER":
            return {
                "response_type": "message",
                "content": (
                    "⚠️ I'm not able to handle that request.\n\n"
                    "I specialise in enterprise account research. Try:\n"
                    "- *'Research [Company Name]'*\n"
                    "- *'Update pain points'*\n"
                    "- *'Compare [Company A] vs [Company B]'*"
                ),
                "plan_changed": False,
                "progress_messages": [],
                "suggestions": [],
            }

        if intent == "DOWNLOAD_PLAN":
            return {
                "response_type": "download",
                "content": "",
                "plan_changed": False,
                "progress_messages": [],
                "suggestions": [],
            }

        if intent == "SHOW_PLAN":
            company_name = self.state.plan.get("company_name", "Not Yet Provided")
            if company_name == "Not Yet Provided":
                return self._static_response("no_company")
            self.state._rendered_hash = ""
            return {
                "response_type": "plan",
                "content": f"### 📊 Here is your Account Plan for **{company_name}**",
                "plan_changed": True,
                "progress_messages": [],
                "suggestions": [],
            }

        if intent == "COMPARE_COMPANIES":
            return await self._pipeline_comparison(compare_targets)

        if intent == "GOAL_UPDATE" and user_goal:
            self.state.update_section("user_goal", user_goal)
            sections_to_update = sections_to_update or ["pain_points", "value_proposition", "action_plan"]
            intent = "SECTION_UPDATE"

        elif intent == "NEW_COMPANY":
            if extracted_company:
                self.state.reset_plan()
                self.state.update_section("company_name", extracted_company)
                if user_goal:
                    self.state.update_section("user_goal", user_goal)
            else:
                if user_goal:
                    self.state.update_section("user_goal", user_goal)

        refreshed_company = self.state.plan.get("company_name", "Not Yet Provided")
        if refreshed_company == "Not Yet Provided":
            return self._static_response("no_company")

        if intent == "SECTION_UPDATE" and sections_to_update:
            return await self._pipeline_section_update(sections_to_update)

        if intent in ("NEW_COMPANY", "GOAL_UPDATE"):
            return await self._pipeline_full_research(refreshed_company)

        # Default: CURRENT_COMPANY follow-up with streaming and multi-turn context
        return await self._pipeline_followup(safe_input, refreshed_company)

    async def _pipeline_full_research(self, company: str) -> Dict[str, Any]:
        goal = self.state.plan.get("user_goal", "General Research")

        # Stage 1: Web search & Market Fundamentals concurrently
        await self._emit_progress(f"🔍 Researching {company} and checking market fundamentals...")
        queries = [
            f"{company} company overview business model revenue 2025",
            f"{company} CEO CTO CFO executives leadership team titles",
            f"{company} strategy news initiatives expansion 2025",
            f"{company} top competitors market share industry comparison",
        ]
        raw_data, financial_data = await asyncio.gather(
            self.tool.async_search_multi(queries),
            FinancialDataTool.async_get_company_financials(company),
        )

        # Stage 2: Deep scraping for top URLs
        await self._emit_progress("📰 Extracting deep web content from top sources...")
        candidate_urls = [
            r["source"] for r in raw_data
            if r.get("source") and r["source"].startswith("http")
        ]
        deep_scraper = DeepWebScraper(timeout_seconds=3.5, max_chars_per_page=2000)
        deep_content = await deep_scraper.scrape_top_urls(candidate_urls, max_urls=3)

        financial_summary = financial_data.get("formatted_snapshot") if financial_data else None
        llm_ready, indexed_sources = self.tool.format_for_llm(
            raw_data,
            deep_articles=deep_content,
            financial_summary=financial_summary,
            return_sources=True,
        )

        source_urls = indexed_sources if indexed_sources else [
            r["source"] for r in raw_data
            if r.get("source") and r["source"] not in (
                "SerpAPI", "SerpAPI/News", "SerpAPI/FAQ", "DDGS", "DDGS/News", "N/A"
            )
        ]

        # Stage 3: LLM synthesis
        await self._emit_progress(f"🧠 Synthesising strategic insights for: {goal}")
        current_state = self.state.get_current_plan()
        current_state["open_questions"] = []
        updated = await self.llm.async_extract_info(llm_ready, current_state)

        if "error" in updated:
            return self._error_response(updated["error"], [])

        # Stage 4: Validation and state reconciliation
        await self._emit_progress("✅ Validating and building Account Plan...")
        questions = updated.pop("open_questions", [])
        warnings = updated.pop("data_warnings", [])
        confidence = updated.pop("data_confidence", {})

        if financial_data and financial_data.get("is_public"):
            confidence["financial_snapshot"] = "HIGH (verified from financial market data)"
            current_fin = updated.get("financial_snapshot", "")
            if not current_fin or current_fin in ("Unknown", "N/A", ""):
                updated["financial_snapshot"] = financial_data["formatted_snapshot"]
        elif not financial_data:
            warnings.append(
                f"No public market ticker found for {company}. Financial metrics are estimated from secondary reports."
            )

        cleaned, issues = PlanOutputValidator.validate(updated)
        if issues:
            logger.warning("_pipeline_full_research validation issues: %s", issues)
        updated = cleaned

        for key, value in updated.items():
            self.state.update_section(key, value)

        if source_urls:
            existing_sources = self.state.plan.get("source_references", [])
            merged_sources = list(dict.fromkeys(existing_sources + source_urls))
            self.state.update_section("source_references", merged_sources)

        if warnings:
            existing = self.state.plan.get("data_warnings", [])
            self.state.update_section("data_warnings", existing + warnings)

        existing_conf = self.state.plan.get("data_confidence", {})
        existing_conf.update(confidence)
        self.state.update_section("data_confidence", existing_conf)

        plan_changed = self.state.has_changed_since_last_render()
        company_name = self.state.plan.get("company_name", company)

        raw_suggestions = ProactiveInsightEngine.generate_suggestions(
            self.state.plan.get("data_confidence", {}),
            failed_sections=[],
        )
        suggestions = [s for s in raw_suggestions if s not in self.state._seen_suggestions]
        self.state._seen_suggestions.update(suggestions)
        self._progress_cb = None

        if questions:
            self.state.open_questions = questions
            return {
                "response_type": "clarification",
                "content": f"### 🛑 Clarification Required\n> **{questions[0]}**\n\n*(Answer below, or type 'skip')*",
                "plan_changed": plan_changed,
                "progress_messages": [],
                "suggestions": [],
            }

        return {
            "response_type": "plan",
            "content": f"### 🟢 Account Plan ready for **{company_name}**",
            "suggestions": suggestions,
            "plan_changed": plan_changed,
            "progress_messages": [],
        }

    async def _pipeline_section_update(self, sections: List[str]) -> Dict[str, Any]:
        company = self.state.plan.get("company_name", "Not Yet Provided")
        goal = self.state.plan.get("user_goal", "General Research")

        if company == "Not Yet Provided":
            return self._static_response("no_company")

        await self._emit_progress(f"🔄 Refreshing: {', '.join(sections)} for {company}...")

        succeeded: List[str] = []
        succeeded_on_retry: List[str] = []
        failed: List[str] = []

        for section in sections:
            old_value = self.state.plan.get(section)
            query_primary = self._build_section_query(section, company)
            raw_primary = await self.tool.async_search_web(query_primary)

            financial_summary = None
            if section == "financial_snapshot":
                fin_data = await FinancialDataTool.async_get_company_financials(company)
                if fin_data and fin_data.get("is_public"):
                    financial_summary = fin_data.get("formatted_snapshot")

            ctx_primary = self.tool.format_for_llm(raw_primary, financial_summary=financial_summary)
            result = await self.llm.async_extract_section(
                section, ctx_primary, self.state.get_current_plan()
            )

            if "error" not in result:
                self._apply_section_result(result, section)
                succeeded.append(section)
                continue

            # Retry with refined query
            query_retry = self._build_section_query_refined(section, company, goal)
            raw_retry = await self.tool.async_search_web(query_retry)
            ctx_retry = self.tool.format_for_llm(raw_retry)
            retry_result = await self.llm.async_extract_section(
                section, ctx_retry, self.state.get_current_plan(), simplified=True
            )

            if "error" not in retry_result:
                self._apply_section_result(retry_result, section)
                succeeded_on_retry.append(section)
                continue

            failed.append(section)

        plan_changed = self.state.has_changed_since_last_render()
        content = f"### Refreshed sections: {', '.join(succeeded + succeeded_on_retry)}"
        return {
            "response_type": "plan",
            "content": content,
            "suggestions": [],
            "plan_changed": plan_changed,
            "progress_messages": [],
        }

    async def _pipeline_followup(self, question: str, company: str) -> Dict[str, Any]:
        FRESH_KEYWORDS = {"latest", "recent", "news", "update", "current", "now", "today", "2025", "2026"}
        needs_fresh = any(kw in question.lower() for kw in FRESH_KEYWORDS)
        recent_context = ""
        if needs_fresh:
            raw = await self.tool.async_search_web(f"{company} {question}")
            recent_context = self.tool.format_for_llm(raw, max_chars=3000)

        # Retrieve recent dialog history for multi-turn conversational context
        history = self.state.get_recent_history(max_turns=6)
        stream_gen = self.llm.async_direct_answer_stream(
            question,
            self.state.get_current_plan(),
            recent_context,
            conversation_history=history,
        )
        return {
            "response_type": "stream",
            "stream_gen": stream_gen,
            "plan_changed": False,
            "progress_messages": [],
            "suggestions": [],
        }

    async def _pipeline_conflict_resolution(self, user_answer: str) -> Dict[str, Any]:
        question = self.state.open_questions.pop(0)
        is_skip = any(p in user_answer.lower() for p in ("skip", "pass", "idk", "ignore"))

        if is_skip:
            self.state._rendered_hash = ""
            return {
                "response_type": "plan",
                "content": "Skipped clarification. Displaying current plan.",
                "plan_changed": True,
                "progress_messages": [],
                "suggestions": [],
            }

        result = await self.llm.async_resolve_conflict(
            question, user_answer, self.state.get_current_plan()
        )
        for key, value in result.items():
            if key in self.state.plan:
                self.state.update_section(key, value)

        self.state._rendered_hash = ""
        return {
            "response_type": "plan",
            "content": "✅ Clarification noted. Updated Account Plan:",
            "plan_changed": True,
            "progress_messages": [],
            "suggestions": [],
        }

    async def _pipeline_comparison(self, companies: List[str]) -> Dict[str, Any]:
        if len(companies) < 2:
            return {
                "response_type": "message",
                "content": "Please name two companies to compare.\nExample: *'Compare Netflix vs Disney+'*",
                "plan_changed": False,
                "progress_messages": [],
                "suggestions": [],
            }

        goal = self.state.plan.get("user_goal", "General Research")
        targets = companies[:2]

        async def _research_one(name: str) -> Dict[str, Any]:
            queries = [
                f"{name} company overview revenue financials 2025",
                f"{name} CEO executives leadership team",
                f"{name} strategy priorities news 2025",
                f"{name} competitors market position",
            ]
            raw = await self.tool.async_search_multi(queries)
            ready = self.tool.format_for_llm(raw)
            state = {"company_name": name, "user_goal": goal}
            return await self.llm.async_extract_info(ready, state)

        results = await asyncio.gather(
            _research_one(targets[0]),
            _research_one(targets[1]),
            return_exceptions=True,
        )

        # Build comparison markdown table
        md = f"## ⚔️  {targets[0]} vs {targets[1]}\n*Sales Context: {goal}*\n\n"
        md += f"| Dimension | {targets[0]} | {targets[1]} |\n|---|---|---|\n"
        for label, key in [
            ("Overview", "company_overview"),
            ("Financials", "financial_snapshot"),
            ("Market Size", "market_revenue"),
            ("Pain Points", "pain_points"),
            ("Value Proposition", "value_proposition"),
        ]:
            val0 = results[0].get(key, "N/A") if isinstance(results[0], dict) else "N/A"
            val1 = results[1].get(key, "N/A") if isinstance(results[1], dict) else "N/A"
            if isinstance(val0, list): val0 = "; ".join(str(x) for x in val0[:3])
            if isinstance(val1, list): val1 = "; ".join(str(x) for x in val1[:3])
            md += f"| **{label}** | {str(val0)[:250]} | {str(val1)[:250]} |\n"

        return {
            "response_type": "comparison",
            "content": md,
            "plan_changed": False,
            "progress_messages": [],
            "suggestions": [],
        }

    def _apply_section_result(self, result: Dict[str, Any], section: str) -> None:
        new_conf = result.pop("data_confidence", {})
        for key, value in result.items():
            self.state.update_section(key, value)
        conf = self.state.plan.get("data_confidence", {})
        conf.update(new_conf)
        self.state.update_section("data_confidence", conf)

    def _build_section_query(self, section: str, company: str) -> str:
        return f"{company} {section.replace('_', ' ')} 2025"

    def _build_section_query_refined(self, section: str, company: str, goal: str) -> str:
        return f"{company} {section.replace('_', ' ')} {goal[:20]}"

    def _static_response(self, response_kind: str, context: str = "") -> Dict[str, Any]:
        messages = {
            "confused": (
                "👋 **I'm your Enterprise Account Plan Research Agent!**\n\n"
                "Tell me:\n"
                "1. **The company** you want to research\n"
                "2. **Your sales goal** (optional)\n\n"
                "Example: *'Research Stripe — I'm pitching our fraud detection API'*"
            ),
            "general": f"I'm currently focused on account research for **{context}**.",
            "no_company": "Please tell me which company to research first!",
        }
        return {
            "response_type": "message",
            "content": messages.get(response_kind, "I didn't understand that. Try again?"),
            "plan_changed": False,
            "progress_messages": [],
            "suggestions": [],
        }

    def _error_response(self, error_msg: str, progress: List[str]) -> Dict[str, Any]:
        return {
            "response_type": "message",
            "content": f"⚠️ Technical error during research: {error_msg}\n\nPlease try again.",
            "plan_changed": False,
            "progress_messages": [],
            "suggestions": [],
        }
