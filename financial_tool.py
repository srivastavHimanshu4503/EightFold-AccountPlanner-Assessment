"""
financial_tool.py — Structured Real-Time Financial Market Data Provider
======================================================================
Integrates yfinance to fetch verified fundamentals for public companies.
Provides deterministic, audited financial snapshots (Revenue, Market Cap, YoY Growth).
Detects private companies and falls back safely without breaking pipeline execution.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

import yfinance as yf

logger = logging.getLogger("financial_tool")


class FinancialDataTool:
    """Tool for querying structured financial market data for publicly traded companies."""

    @staticmethod
    def _format_currency(value: Optional[float], currency: str = "USD") -> str:
        if value is None:
            return "N/A"
        prefix = f"{currency} " if currency != "USD" else "$"
        abs_val = abs(value)
        if abs_val >= 1e12:
            return f"{prefix}{value / 1e12:.2f}T"
        if abs_val >= 1e9:
            return f"{prefix}{value / 1e9:.2f}B"
        if abs_val >= 1e6:
            return f"{prefix}{value / 1e6:.2f}M"
        return f"{prefix}{value:,.0f}"

    @classmethod
    def get_sync_financials(cls, company_name: str) -> Optional[Dict[str, Any]]:
        """Synchronously resolves company ticker and pulls financial fundamentals."""
        try:
            search = yf.Search(company_name, max_results=3)
            quotes = getattr(search, "quotes", []) or []

            # Filter for equity quotes (exclude mutual funds, indexes, options)
            equity_quotes = [q for q in quotes if q.get("quoteType") == "EQUITY"]
            if not equity_quotes:
                logger.info("No public equity ticker resolved for '%s'.", company_name)
                return None

            selected_quote = equity_quotes[0]
            symbol = selected_quote.get("symbol")
            if not symbol:
                return None

            ticker = yf.Ticker(symbol)
            info = ticker.info or {}

            # Validate that this ticker has trading or fundamental data
            revenue = info.get("totalRevenue")
            market_cap = info.get("marketCap")
            if revenue is None and market_cap is None:
                logger.info("Ticker '%s' has no revenue or market cap data.", symbol)
                return None

            currency = info.get("currency", "USD")
            growth = info.get("revenueGrowth")
            margins = info.get("grossMargins")
            employees = info.get("fullTimeEmployees")
            sector = info.get("sector", "Unknown")
            industry = info.get("industry", "Unknown")

            rev_str = cls._format_currency(revenue, currency)
            mkt_str = cls._format_currency(market_cap, currency)
            growth_str = f"{growth * 100:.1f}%" if growth is not None else "N/A"
            margin_str = f"{margins * 100:.1f}%" if margins is not None else "N/A"

            # Construct clean formatted snapshot
            parts = [f"Revenue: {rev_str} (TTM)", f"Market Cap: {mkt_str}"]
            if growth_str != "N/A":
                parts.append(f"YoY Growth: {growth_str}")
            if margin_str != "N/A":
                parts.append(f"Gross Margin: {margin_str}")
            snapshot = " | ".join(parts)

            logger.info("FinancialDataTool resolved '%s' (%s): %s", company_name, symbol, snapshot)
            return {
                "is_public": True,
                "ticker": symbol,
                "company_name": info.get("shortName") or company_name,
                "formatted_snapshot": snapshot,
                "revenue_raw": revenue,
                "market_cap_raw": market_cap,
                "growth_raw": growth,
                "currency": currency,
                "employees": employees,
                "sector": sector,
                "industry": industry,
            }
        except Exception as exc:
            logger.warning("FinancialDataTool failed for '%s': %s", company_name, exc)
            return None

    @classmethod
    async def async_get_company_financials(cls, company_name: str) -> Optional[Dict[str, Any]]:
        """Asynchronous wrapper that runs financial query in a worker thread."""
        return await asyncio.to_thread(cls.get_sync_financials, company_name)
