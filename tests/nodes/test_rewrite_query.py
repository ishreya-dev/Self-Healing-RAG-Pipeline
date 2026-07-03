"""TRD 5.4 Query Rewriter tests: failure falls back to original query."""
from unittest.mock import MagicMock, patch

from graph.nodes.rewrite_query import rewrite_query_node
from graph.state import init_state


@patch("llm.client.get_llm_client")
def test_rewrite_query_success(mock_get_client):
    mock_client = MagicMock()
    mock_client.invoke.return_value.content = "What is the exact refund window in days?"
    mock_get_client.return_value = mock_client

    state = init_state("refund question")
    state["critique_result"] = {"verdict": "FAIL", "reasoning": "vague", "missing_information": ["exact days"]}

    result = rewrite_query_node(state)
    assert result["rewritten_query"] == "What is the exact refund window in days?"


@patch("llm.client.get_llm_client")
def test_rewrite_query_falls_back_on_llm_error(mock_get_client):
    mock_client = MagicMock()
    mock_client.invoke.side_effect = RuntimeError("timeout")
    mock_get_client.return_value = mock_client

    state = init_state("original refund question")
    state["critique_result"] = {"verdict": "FAIL", "reasoning": "vague", "missing_information": ["exact days"]}

    result = rewrite_query_node(state)
    assert result["rewritten_query"] == "original refund question"
