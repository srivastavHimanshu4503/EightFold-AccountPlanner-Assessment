"""
test_sqlite_persistence.py — Unit tests for SQLiteSessionStore and conversation memory
"""
import os
import tempfile
import pytest
from agent.state.sqlite import SQLiteSessionStore
from agent.state.plan_state import AccountPlanState


@pytest.fixture
def temp_sqlite_store():
    tf = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    db_path = tf.name
    tf.close()  # Close handle on Windows so SQLite can use it
    store = SQLiteSessionStore(db_path=db_path)
    yield store
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except OSError:
            pass


def test_sqlite_save_and_load_plan(temp_sqlite_store, sample_plan_data):
    session_id = "user_session_123"
    temp_sqlite_store.save_plan(session_id, sample_plan_data)

    loaded = temp_sqlite_store.load_plan(session_id)
    assert loaded is not None
    assert loaded["company_name"] == "Stripe"
    assert loaded["user_goal"] == "Sell enterprise fraud detection API"
    assert len(loaded["competitors"]) == 2


def test_sqlite_list_and_delete_plan(temp_sqlite_store, sample_plan_data):
    temp_sqlite_store.save_plan("s1", {"company_name": "Apple", "user_goal": "Cloud"})
    temp_sqlite_store.save_plan("s2", {"company_name": "Google", "user_goal": "AI"})

    plans = temp_sqlite_store.list_plans()
    assert len(plans) == 2
    names = [p["company_name"] for p in plans]
    assert "Apple" in names
    assert "Google" in names

    assert temp_sqlite_store.delete_plan("s1") is True
    assert temp_sqlite_store.load_plan("s1") is None
    assert len(temp_sqlite_store.list_plans()) == 1


def test_sqlite_conversation_history(temp_sqlite_store):
    session_id = "chat_session_456"
    temp_sqlite_store.add_history(session_id, "user", "Who is the CEO of Stripe?")
    temp_sqlite_store.add_history(session_id, "assistant", "Patrick Collison is the CEO.")
    temp_sqlite_store.add_history(session_id, "user", "And the CFO?")

    history = temp_sqlite_store.get_history(session_id, limit=2)
    assert len(history) == 2
    # In chronological order
    assert history[0]["role"] == "assistant"
    assert history[1]["role"] == "user"
    assert history[1]["content"] == "And the CFO?"


def test_plan_state_with_sqlite_persistence(temp_sqlite_store):
    session_id = "persisted_session"
    state1 = AccountPlanState(session_id=session_id, store=temp_sqlite_store)
    state1.update_section("company_name", "Netflix")
    state1.update_section("user_goal", "Sell compression codec")
    state1.add_message_to_history("user", "Hello")

    # Second instance with same session_id should reload from disk
    state2 = AccountPlanState(session_id=session_id, store=temp_sqlite_store)
    assert state2.plan["company_name"] == "Netflix"
    assert state2.plan["user_goal"] == "Sell compression codec"
    history = state2.get_recent_history(5)
    assert len(history) == 1
    assert history[0]["content"] == "Hello"
