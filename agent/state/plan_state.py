"""
agent.state.plan_state — AccountPlanState with Change Detection & Memory
=======================================================================
Per-session state management with SHA-256 change detection, deep copy safety,
multi-turn conversation memory buffer, and optional persistence integration.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional, Set

from agent.models.plan import AccountPlanSchema
from agent.state.base import BaseSessionStore

logger = logging.getLogger("plan_state")


class AccountPlanState:
    """
    Per-session state for an Account Plan with multi-turn conversation memory.
    """

    def _default_plan(self) -> Dict[str, Any]:
        """Returns a fresh, fully-typed Account Plan skeleton using AccountPlanSchema."""
        return AccountPlanSchema.create_default().to_dict()

    def __init__(
        self,
        session_id: Optional[str] = None,
        store: Optional[BaseSessionStore] = None,
    ) -> None:
        self.session_id = session_id or "default_session"
        self.store = store
        self.plan: Dict[str, Any] = self._default_plan()
        self.open_questions: List[str] = []
        self._rendered_hash: str = ""
        self._seen_suggestions: Set[str] = set()
        # In-memory conversation history buffer: list of {"role": "user"|"assistant", "content": str}
        self.conversation_history: List[Dict[str, str]] = []

        # Attempt to load saved plan if persistent store is supplied
        if self.store and self.session_id:
            saved = self.store.load_plan(self.session_id)
            if saved:
                self.plan = saved
                logger.info("Restored plan for session '%s' from persistent store.", self.session_id)

    def reset_plan(self) -> None:
        """Full state reset for a company pivot."""
        self.plan = self._default_plan()
        self.open_questions = []
        self._rendered_hash = ""
        self._seen_suggestions = set()
        self.conversation_history = []
        if self.store:
            self.store.save_plan(self.session_id, self.plan)

    def update_section(self, section_key: str, data: Any) -> bool:
        """Safely updates a single section and triggers persistent save if store is configured."""
        if section_key not in self.plan:
            logger.warning("update_section: unknown field '%s' — skipping.", section_key)
            return False
        self.plan[section_key] = data
        if self.store:
            self.store.save_plan(self.session_id, self.plan)
        return True

    def get_current_plan(self) -> Dict[str, Any]:
        """Returns a deep copy of the plan that is safe to mutate externally."""
        copy: Dict[str, Any] = {}
        for k, v in self.plan.items():
            copy[k] = list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)
        return copy

    def compute_hash(self) -> str:
        """SHA-256 of the serialized plan for change detection."""
        return hashlib.sha256(
            json.dumps(self.plan, sort_keys=True, default=str).encode()
        ).hexdigest()

    def has_changed_since_last_render(self) -> bool:
        """Returns True if the plan changed since last render check."""
        new_hash = self.compute_hash()
        if new_hash != self._rendered_hash:
            self._rendered_hash = new_hash
            return True
        return False

    def add_message_to_history(self, role: str, content: str) -> None:
        """Appends a turn to conversation memory and saves to persistent store if enabled."""
        entry = {"role": role, "content": content}
        self.conversation_history.append(entry)
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
        if self.store:
            self.store.add_history(self.session_id, role, content)

    def get_recent_history(self, max_turns: int = 6) -> List[Dict[str, str]]:
        """Returns recent conversation turns for context in follow-up Q&A."""
        if self.store:
            return self.store.get_history(self.session_id, limit=max_turns)
        return self.conversation_history[-max_turns:]
