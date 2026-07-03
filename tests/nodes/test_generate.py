"""TRD 5.2 Generator tests."""
from unittest.mock import MagicMock, patch

from graph.nodes.generate import generate_node
from graph.state import init_state


@patch("llm.client.get_llm_client")
def test_generate_node_sets_draft_answer(mock_get_client):
    mock_client = MagicMock()
    mock_client.invoke.return_value.content = "  The refund window is 30 days.  "
    mock_get_client.return_value = mock_client

    state = init_state("refund question")
    state["retrieved_chunks"] = [{"id": "c1", "text": "30 days", "metadata": {}}]

    result = generate_node(state)
    assert result["draft_answer"] == "The refund window is 30 days."
