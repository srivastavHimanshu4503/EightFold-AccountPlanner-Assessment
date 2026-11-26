"""
deep_scraper.py — Two-Stage Deep Web Scraper for Full Article Extraction
========================================================================
Fetches full-page web content for top organic search results using httpx
and extracts clean article body text using trafilatura, stripping boilerplate,
navbars, cookie notices, and advertisements.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Dict, List, Optional

import httpx
import trafilatura

logger = logging.getLogger("deep_scraper")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class DeepWebScraper:
    """Asynchronous deep-page content extractor."""

    def __init__(self, timeout_seconds: float = 3.5, max_chars_per_page: int = 2500) -> None:
        self.timeout = timeout_seconds
        self.max_chars = max_chars_per_page

    async def fetch_page_text(self, url: str) -> Optional[str]:
        """Fetches and extracts the core textual content of a single web page."""
        if not url or not url.startswith("http"):
            return None

        # Exclude file downloads, PDFs, or known unparseable binaries
        if any(url.lower().endswith(ext) for ext in (".pdf", ".zip", ".exe", ".png", ".jpg")):
            return None

        try:
            async with httpx.AsyncClient(
                headers=DEFAULT_HEADERS,
                timeout=self.timeout,
                follow_redirects=True,
                verify=False,  # Avoid SSL failures on corporate or misconfigured certificates
            ) as client:
                resp = await client.get(url)
                if resp.status_code != 200:
                    logger.debug("Scraper HTTP %d for %s", resp.status_code, url[:60])
                    return None

                html = resp.text
                if not html or len(html) < 200:
                    return None

                # Extract main body text with trafilatura
                extracted = trafilatura.extract(
                    html,
                    include_comments=False,
                    include_tables=True,
                    no_fallback=False,
                    favor_precision=True,
                )

                if extracted and len(extracted.strip()) > 100:
                    cleaned = " ".join(extracted.split())
                    if len(cleaned) > self.max_chars:
                        cleaned = cleaned[:self.max_chars] + "..."
                    logger.info("Scraped %d chars from '%s'", len(cleaned), url[:60])
                    return cleaned

                return None
        except Exception as exc:
            logger.debug("Scraper error for '%s': %s", url[:60], exc)
            return None

    async def scrape_top_urls(self, urls: List[str], max_urls: int = 3) -> Dict[str, str]:
        """
        Scrapes top N candidate URLs concurrently.
        Returns a dict mapping {url: extracted_text}.
        """
        unique_urls = list(dict.fromkeys(
            u for u in urls if u and u.startswith("http") and not any(
                skip in u.lower() for skip in ("youtube.com", "twitter.com", "x.com", "instagram.com")
            )
        ))[:max_urls]

        if not unique_urls:
            return {}

        logger.info("Scraping deep content for %d URLs...", len(unique_urls))
        tasks = [self.fetch_page_text(url) for url in unique_urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        scraped: Dict[str, str] = {}
        for url, res in zip(unique_urls, results):
            if isinstance(res, str) and res:
                scraped[url] = res

        logger.info("Successfully extracted full text from %d/%d pages.", len(scraped), len(unique_urls))
        return scraped
