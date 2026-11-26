"""
agent.state.base — Abstract Base Class for Plan Session Storage
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseSessionStore(ABC):
    """Abstract interface for storing and retrieving account plans and chat memory."""

    @abstractmethod
    def save_plan(self, session_id: str, plan_data: Dict[str, Any]) -> None:
        """Persists the plan state for a given session."""
        pass

    @abstractmethod
    def load_plan(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Loads the plan state for a given session."""
        pass

    @abstractmethod
    def list_plans(self) -> List[Dict[str, Any]]:
        """Lists metadata of all stored plans."""
        pass

    @abstractmethod
    def delete_plan(self, session_id: str) -> bool:
        """Deletes a plan by session_id."""
        pass

    @abstractmethod
    def add_history(self, session_id: str, role: str, content: str) -> None:
        """Appends a message to the session's conversation history."""
        pass

    @abstractmethod
    def get_history(self, session_id: str, limit: int = 10) -> List[Dict[str, str]]:
        """Retrieves recent conversation history for multi-turn Q&A context."""
        pass
