"""
agent.tools.cache — Search Cache with Concurrency Guards
"""
from __future__ import annotations
import logging
import time
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("search_cache")


class SearchCache:
    """Simple TTL-based in-memory cache for search results with in-flight guard."""

    def __init__(self, ttl_seconds: int = 300) -> None:
        self._store: Dict[str, Tuple[float, List[Dict]]] = {}
        self.ttl = ttl_seconds
        self._in_flight: set = set()

    def get(self, key: str) -> Optional[List[Dict]]:
        entry = self._store.get(key)
        if entry:
            ts, data = entry
            if time.monotonic() - ts < self.ttl:
                logger.info("Cache HIT: '%s'", key[:70])
                return data
            del self._store[key]
        return None

    def set(self, key: str, data: List[Dict]) -> None:
        self._store[key] = (time.monotonic(), data)
        self._in_flight.discard(key)

    def is_in_flight(self, key: str) -> bool:
        return key in self._in_flight

    def mark_in_flight(self, key: str) -> None:
        self._in_flight.add(key)

    def clear(self) -> None:
        self._store.clear()
