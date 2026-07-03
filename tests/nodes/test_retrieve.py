"""TRD 5.1 Retriever tests: chunk assembly + empty-result handling."""
from unittest.mock import patch

from graph.nodes.retrieve import retrieve_node
from graph.state import init_state


@patch("graph.nodes.retrieve.faiss_lookup")
def test_retrieve_node_populates_chunks(mock_lookup):
    mock_lookup.return_value = [{"id": "c1", "text": "some text", "metadata": {}}]
    state = init_state("a question")
    result = retrieve_node(state)
    assert result["retrieved_chunks"] == mock_lookup.return_value
    assert result["trace"][-1]["retrieved_count"] == 1


@patch("graph.nodes.retrieve.faiss_lookup")
def test_retrieve_node_handles_empty_results(mock_lookup):
    """TRD 5.1 failure behavior: empty list, not an exception."""
    mock_lookup.return_value = []
    state = init_state("obscure question")
    result = retrieve_node(state)
    assert result["retrieved_chunks"] == []
    assert result["trace"][-1]["retrieved_count"] == 0
