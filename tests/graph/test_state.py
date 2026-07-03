"""Tests for graph/state.py — TRD 4.1 schema + immutability rule."""
from graph.state import init_state


def test_init_state_defaults():
    state = init_state("What is the refund policy?")
    assert state["user_query"] == "What is the refund policy?"
    assert state["rewritten_query"] == state["user_query"]
    assert state["retry_count"] == 0
    assert state["retrieved_chunks"] == []
    assert state["trace"] == []
    assert state["api_response"] is None


def test_init_state_custom_params():
    state = init_state("q", max_retries=5, critic_mode="strict", include_trace=False)
    assert state["max_retries"] == 5
    assert state["critic_mode"] == "strict"
    assert state["include_trace"] is False


def test_user_query_immutability_convention():
    """user_query should never be reassigned by any node (TRD 4.1 IMMUTABILITY RULE).
    This test documents the contract; enforcement is by code review / node design."""
    state = init_state("original question")
    original = state["user_query"]
    state["rewritten_query"] = "a completely different query"
    assert state["user_query"] == original
