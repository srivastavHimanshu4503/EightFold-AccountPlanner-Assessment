"""
test_deep_scraper.py — Unit tests for DeepWebScraper
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, patch, MagicMock
from deep_scraper import DeepWebScraper


def _run_async(coro):
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def test_scraper_ignores_invalid_urls():
    async def _test():
        scraper = DeepWebScraper()
        assert await scraper.fetch_page_text("") is None
        assert await scraper.fetch_page_text("ftp://invalid.com") is None
        assert await scraper.fetch_page_text("https://site.com/doc.pdf") is None
        assert await scraper.fetch_page_text("https://site.com/image.png") is None

    _run_async(_test())


def test_scraper_extracts_article_body():
    async def _test():
        sample_html = """
        <html>
          <head><title>Stripe Launches New Product</title></head>
          <body>
            <nav>Nav item 1 | Nav item 2</nav>
            <article>
              <h1>Stripe Expands Enterprise Infrastructure</h1>
              <p>Stripe announced a major suite of enterprise billing tools designed for Fortune 500 platforms.</p>
              <p>The tools support automated multi-currency reconciliation across 130 countries worldwide.</p>
            </article>
            <footer>Privacy Policy | Terms of Service</footer>
          </body>
        </html>
        """
        scraper = DeepWebScraper(timeout_seconds=2.0)

        # Mock httpx response
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = sample_html

        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = mock_resp
            text = await scraper.fetch_page_text("https://techcrunch.com/stripe-enterprise")
            assert text is not None
            assert "Stripe Expands Enterprise Infrastructure" in text
            assert "Fortune 500" in text
            # Nav and footer should not dominate
            assert "Nav item" not in text

    _run_async(_test())


def test_scrape_top_urls():
    async def _test():
        scraper = DeepWebScraper()

        # Mock fetch_page_text
        with patch.object(scraper, "fetch_page_text", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.side_effect = ["Article 1 content text", "Article 2 content text"]

            urls = ["https://site1.com/a", "https://site2.com/b"]
            results = await scraper.scrape_top_urls(urls, max_urls=2)

            assert len(results) == 2
            assert results["https://site1.com/a"] == "Article 1 content text"
            assert results["https://site2.com/b"] == "Article 2 content text"

    _run_async(_test())
