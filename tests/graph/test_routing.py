"""
Tests for graph/routing.py — TRD 7.4 Fallback Routing Guarantees:
  1. Every execution path terminates.
  2. Fallback is always reachable.
  3. No hanging/undefined states.
"""
import pytest

from graph.routing import route_after_critique, should_skip_rewrite
from graph.state import init_state, new_trace_entry


def _state_with_verdict(verdict, retry_count=0, max_retries=2):
    state = init_state("test query", max_retries=max_retries)
    state["retry_count"] = retry_count
    state["draft_answer"] = "some answer"
    state["critique_result"] = {
        "verdict": verdict,
        "reasoning": "test",
        "missing_information": [] if verdict == "PASS" else ["missing fact"],
    }
    state["trace"].append(new_trace_entry(1, "test query"))
    return state


def test_pass_routes_to_success():
    state = _state_with_verdict("PASS")
    assert route_after_critique(state) == "success"
    assert state.get("final_answer", "") == ""
    assert state["retry_count"] == 0


def test_fail_with_retries_available_routes_to_retry():
    state = _state_with_verdict("FAIL", retry_count=0, max_retries=2)
    result = route_after_critique(state)
    assert result == "retry"
    assert state["retry_count"] == 1  # incremented before routing


def test_fail_at_max_retries_routes_to_fallback():
    state = _state_with_verdict("FAIL", retry_count=2, max_retries=2)
    result = route_after_critique(state)
    assert result == "fallback"


@pytest.mark.parametrize("max_retries", [0, 1, 2, 5])
def test_bounded_retry_count_guarantees_termination(max_retries):
    """Simulates worst case: FAIL every cycle. Must reach fallback within max_retries+1 cycles."""
    state = init_state("test", max_retries=max_retries)
    state["draft_answer"] = "answer"

    for cycle in range(max_retries + 2):  # +2 as a safety margin to detect infinite loop
        state["trace"].append(new_trace_entry(cycle + 1, "test"))
        state["critique_result"] = {"verdict": "FAIL", "reasoning": "x", "missing_information": ["y"]}
        result = route_after_critique(state)
        if result == "fallback":
            assert state["retry_count"] <= max_retries + 1
            return

    pytest.fail("route_after_critique never reached fallback — infinite loop risk")


def test_should_skip_rewrite_detects_identical_chunks():
    state = init_state("test", max_retries=3)
    e1 = new_trace_entry(1, "query A")
    e1["retrieved_chunk_ids"] = ["c1", "c2"]
    e2 = new_trace_entry(2, "query B")
    e2["retrieved_chunk_ids"] = ["c1", "c2"]
    state["trace"] = [e1, e2]
    assert should_skip_rewrite(state) is True


def test_should_skip_rewrite_false_for_distinct_cycles():
    state = init_state("test", max_retries=3)
    e1 = new_trace_entry(1, "totally different query about refunds")
    e1["retrieved_chunk_ids"] = ["c1"]
    e2 = new_trace_entry(2, "another unrelated query about shipping")
    e2["retrieved_chunk_ids"] = ["c9"]
    state["trace"] = [e1, e2]
    assert should_skip_rewrite(state) is False
