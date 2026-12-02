"""
test_state.py — Tests for AccountPlanState
"""
import pytest
from research_agent import AccountPlanState


def test_state_initialization():
    state = AccountPlanState()
    plan = state.get_current_plan()
    assert plan["company_name"] == "Not Yet Provided"
    assert plan["user_goal"] == "Not Yet Provided"
    assert plan["company_overview"] == "Unknown"
    assert isinstance(plan["competitors"], list)
    assert len(plan["competitors"]) == 0
    assert len(state.open_questions) == 0


def test_state_update_section():
    state = AccountPlanState()
    assert state.update_section("company_name", "Acme Corp") is True
    assert state.plan["company_name"] == "Acme Corp"

    # Reject unknown field
    assert state.update_section("unknown_field_123", "value") is False
    assert "unknown_field_123" not in state.plan


def test_state_reset():
    state = AccountPlanState()
    state.update_section("company_name", "Acme Corp")
    state.open_questions = ["Clarification needed?"]
    state.reset_plan()

    assert state.plan["company_name"] == "Not Yet Provided"
    assert len(state.open_questions) == 0
    assert len(state._seen_suggestions) == 0


def test_state_immutability():
    state = AccountPlanState()
    state.update_section("competitors", ["CompA", "CompB"])
    plan_copy = state.get_current_plan()

    # Mutating returned copy should not corrupt internal state
    plan_copy["competitors"].append("CompC")
    assert "CompC" not in state.plan["competitors"]


def test_state_change_detection():
    state = AccountPlanState()
    # First call: hash changes from empty "" to current hash
    assert state.has_changed_since_last_render() is True
    # Immediate second call with no mutations returns False
    assert state.has_changed_since_last_render() is False

    # Mutating a field triggers change detection
    state.update_section("company_name", "Eightfold AI")
    assert state.has_changed_since_last_render() is True
    assert state.has_changed_since_last_render() is False
