"""
agent.tools.search — Web search layer with fallback, caching, and formatting
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Dict, List, Optional

from ddgs import DDGS
from serpapi import GoogleSearch

from agent.tools.cache import SearchCache

logger = logging.getLogger("research_tool")


class ResearchTool:
    """
    Web search layer with graceful fallback (SerpAPI → DuckDuckGo),
    TTL caching, and async wrappers for non-blocking execution.
    """

    def __init__(self, max_results: int = 5) -> None:
        self.max_results = max_results
        self.serp_key: Optional[str] = os.getenv("SERP_API_KEY")
        self._cache = SearchCache(ttl_seconds=300)

    def search_web(self, query: str) -> List[Dict[str, str]]:
        cached = self._cache.get(query)
        if cached is not None:
            return cached

        if self._cache.is_in_flight(query):
            logger.info("Query '%s' already in-flight — waiting for cache...", query[:70])
            deadline = time.monotonic() + 10
            while self._cache.is_in_flight(query) and time.monotonic() < deadline:
                time.sleep(0.1)
            cached = self._cache.get(query)
            if cached is not None:
                return cached

        self._cache.mark_in_flight(query)
        logger.info("Searching web: '%s'", query[:70])
        try:
            results = self._try_serpapi(query) or self._try_ddgs(query)
        finally:
            self._cache._in_flight.discard(query)
        self._cache.set(query, results)
        return results

    def _try_serpapi(self, query: str) -> Optional[List[Dict[str, str]]]:
        if not self.serp_key:
            return None
        try:
            organic = GoogleSearch({"q": query, "api_key": self.serp_key}).get_dict()
            if "error" in organic:
                raise RuntimeError(f"SerpAPI: {organic['error']}")
            news = GoogleSearch(
                {"q": query, "tbm": "nws", "api_key": self.serp_key}
            ).get_dict()

            results: List[Dict] = []
            for faq in organic.get("related_questions", [])[:2]:
                results.append({
                    "category": "VERIFIED_FAQ",
                    "title":    faq.get("question", "FAQ"),
                    "snippet":  faq.get("snippet", ""),
                    "date":     "",
                    "source":   "SerpAPI/FAQ",
                })
            for r in organic.get("organic_results", [])[:self.max_results]:
                results.append({
                    "category": "COMPANY_DATA",
                    "title":    r.get("title", ""),
                    "snippet":  r.get("snippet", ""),
                    "date":     r.get("date", ""),
                    "source":   r.get("link", "SerpAPI"),
                })
            for n in news.get("news_results", [])[:self.max_results]:
                results.append({
                    "category": "RECENT_NEWS",
                    "title":    n.get("title", ""),
                    "snippet":  n.get("snippet", ""),
                    "date":     n.get("date", ""),
                    "source":   n.get("link", "SerpAPI/News"),
                })

            logger.info("SerpAPI → %d results for '%s'", len(results), query[:60])
            return results or None
        except Exception as exc:
            logger.warning("SerpAPI unavailable (%s). Falling back to DDGS.", exc)
            return None

    def _try_ddgs(self, query: str) -> List[Dict[str, str]]:
        results: List[Dict] = []
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=self.max_results) or []:
                    results.append({
                        "category": "COMPANY_DATA",
                        "title":    r.get("title", ""),
                        "snippet":  r.get("body", ""),
                        "date":     "",
                        "source":   r.get("href", "DDGS"),
                    })
                try:
                    for r in ddgs.news(query, max_results=self.max_results) or []:
                        results.append({
                            "category": "RECENT_NEWS",
                            "title":    r.get("title", ""),
                            "snippet":  r.get("body", ""),
                            "date":     r.get("date", ""),
                            "source":   r.get("url", "DDGS/News"),
                        })
                except Exception as news_exc:
                    logger.warning("DDGS news() failed for '%s': %s", query[:60], news_exc)

            logger.info("DDGS → %d results for '%s'", len(results), query[:60])
        except Exception as exc:
            logger.error("DDGS text() failed: %s", exc)
        return results

    async def async_search_web(self, query: str) -> List[Dict[str, str]]:
        return await asyncio.to_thread(self.search_web, query)

    async def async_search_multi(self, queries: List[str]) -> List[Dict[str, str]]:
        batches = await asyncio.gather(*[self.async_search_web(q) for q in queries])
        merged: List[Dict] = []
        seen: set = set()
        for batch in batches:
            for r in batch:
                if r["title"] not in seen:
                    merged.append(r)
                    seen.add(r["title"])
        return merged

    @staticmethod
    def format_for_llm(
        results: List[Dict[str, str]],
        deep_articles: Optional[Dict[str, str]] = None,
        financial_summary: Optional[str] = None,
        max_chars: int = 14_000,
        return_sources: bool = False,
    ) -> Any:
        deep_articles = deep_articles or {}
        PRIORITY = {"COMPANY_DATA": 0, "VERIFIED_FAQ": 1, "RECENT_NEWS": 2}
        results = sorted(results, key=lambda r: PRIORITY.get(r.get("category", ""), 99))

        parts: List[str] = []
        source_refs: List[str] = []
        source_index_map: Dict[str, int] = {}

        if financial_summary:
            parts.append(
                f"=== 🏛️ VERIFIED FINANCIAL MARKET DATA (yfinance) ===\n"
                f"{financial_summary}\n"
                f"(Instruction: Prefer this verified financial data over unconfirmed search snippets for financial_snapshot)\n\n"
            )

        total = sum(len(p) for p in parts)

        for res in results:
            source_url = str(res.get("source", "")).strip()
            if source_url and source_url.startswith("http"):
                if source_url not in source_index_map:
                    idx = len(source_index_map) + 1
                    source_index_map[source_url] = idx
                    desc = res.get("title") or "Source"
                    source_refs.append(f"[{idx}] {source_url} — {desc}")
                citation_tag = f" [Source {source_index_map[source_url]}]"
            else:
                citation_tag = ""

            date_tag   = f" [{res.get('date', '')}]" if res.get("date") else ""
            source_tag = f" (URL: {source_url})" if source_url else ""

            article_snippet = res.get("snippet", "No data")
            deep_text = deep_articles.get(source_url)
            deep_section = f"\nFull Article Excerpt: {deep_text[:800]}..." if deep_text else ""

            chunk = (
                f"--- {res.get('category', 'INFO')}{citation_tag}{date_tag}{source_tag} ---\n"
                f"Title: {res.get('title', 'Unknown')}\n"
                f"Snippet: {article_snippet}{deep_section}\n\n"
            )
            if total + len(chunk) > max_chars:
                break
            parts.append(chunk)
            total += len(chunk)

        formatted_str = "".join(parts)
        if return_sources:
            return formatted_str, source_refs
        return formatted_str
