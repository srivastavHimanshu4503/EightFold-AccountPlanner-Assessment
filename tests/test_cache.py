"""
test_cache.py — Unit tests for SearchCache
"""
import time
import pytest
from research_agent import SearchCache


def test_cache_hit_and_miss():
    cache = SearchCache(ttl_seconds=2)
    sample_results = [{"title": "Stripe Overview", "snippet": "Stripe powers payments."}]

    assert cache.get("stripe query") is None

    cache.set("stripe query", sample_results)
    assert cache.get("stripe query") == sample_results


def test_cache_ttl_expiry():
    cache = SearchCache(ttl_seconds=1)
    cache.set("query", [{"title": "Data"}])
    assert cache.get("query") is not None

    time.sleep(1.1)
    assert cache.get("query") is None


def test_cache_in_flight():
    cache = SearchCache(ttl_seconds=10)
    assert cache.is_in_flight("test") is False
    cache.mark_in_flight("test")
    assert cache.is_in_flight("test") is True
    cache.set("test", [])
    assert cache.is_in_flight("test") is False


def test_cache_clear():
    cache = SearchCache(ttl_seconds=10)
    cache.set("q1", [{"title": "1"}])
    cache.set("q2", [{"title": "2"}])
    cache.clear()
    assert cache.get("q1") is None
    assert cache.get("q2") is None
