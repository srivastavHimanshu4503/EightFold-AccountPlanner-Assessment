"""
agent.tools — Tool layer for search, scraping, cache, and financial metrics
"""
from agent.tools.cache import SearchCache
from agent.tools.search import ResearchTool
from agent.tools.finance import FinancialDataTool
from agent.tools.scraper import DeepWebScraper

__all__ = ["SearchCache", "ResearchTool", "FinancialDataTool", "DeepWebScraper"]
