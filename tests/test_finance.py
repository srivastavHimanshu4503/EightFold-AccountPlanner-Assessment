"""
test_finance.py — Unit tests for FinancialDataTool
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch
from financial_tool import FinancialDataTool


def _run_async(coro):
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def test_format_currency():
    fmt = FinancialDataTool._format_currency
    assert fmt(None) == "N/A"
    assert fmt(2.5e12) == "$2.50T"
    assert fmt(14.2e9) == "$14.20B"
    assert fmt(500e6) == "$500.00M"
    assert fmt(12000) == "$12,000"
    assert fmt(1e9, currency="EUR") == "EUR 1.00B"


@patch("yfinance.Search")
@patch("yfinance.Ticker")
def test_get_sync_financials_public_success(mock_ticker_cls, mock_search_cls):
    mock_search = MagicMock()
    mock_search.quotes = [
        {"quoteType": "EQUITY", "symbol": "MSFT"}
    ]
    mock_search_cls.return_value = mock_search

    mock_ticker = MagicMock()
    mock_ticker.info = {
        "shortName": "Microsoft Corporation",
        "totalRevenue": 245000000000,
        "marketCap": 3100000000000,
        "revenueGrowth": 0.152,
        "grossMargins": 0.698,
        "currency": "USD",
        "sector": "Technology",
    }
    mock_ticker_cls.return_value = mock_ticker

    res = FinancialDataTool.get_sync_financials("Microsoft")
    assert res is not None
    assert res["is_public"] is True
    assert res["ticker"] == "MSFT"
    assert "Revenue: $245.00B" in res["formatted_snapshot"]
    assert "Market Cap: $3.10T" in res["formatted_snapshot"]
    assert "YoY Growth: 15.2%" in res["formatted_snapshot"]


@patch("yfinance.Search")
def test_get_sync_financials_private_company(mock_search_cls):
    mock_search = MagicMock()
    # Mutual fund or no equity found
    mock_search.quotes = [{"quoteType": "MUTUALFUND", "symbol": "XYZ"}]
    mock_search_cls.return_value = mock_search

    res = FinancialDataTool.get_sync_financials("Stripe")
    assert res is None


def test_async_get_company_financials():
    async def _test():
        with patch.object(FinancialDataTool, "get_sync_financials", return_value={"is_public": True, "ticker": "AAPL"}):
            res = await FinancialDataTool.async_get_company_financials("Apple")
            assert res is not None
            assert res["ticker"] == "AAPL"

    _run_async(_test())
