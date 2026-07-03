"""
End-to-end graph tests using mocked LLM/retrieval calls, verifying the four
core behaviors from the TRD / project brief:
  1. Retrieval from a vector store
  2. Generation grounded in retrieved chunks
  3. Critic evaluates grounding
  4. On FAIL: reformulate + retry, or gracefully fall back
"""
from unittest.mock import patch

from graph.build_graph import run_query


FAKE_CHUNK = {"id": "doc1_chunk_0", "text": "Refunds are processed within 30 business days.", "metadata": {"document_id": "doc1"}}


def _mock_llm_response(json_mode_sequence):
    """Returns a side_effect function cycling through a list of canned responses."""
    calls = {"n": 0}

    def _invoke(prompt, model, temperature=0.0, max_tokens=500, response_format_json=False):
        class R:
            def __init__(self, content):
                self.content = content
        idx = min(calls["n"], len(json_mode_sequence) - 1)
        calls["n"] += 1
        return R(json_mode_sequence[idx])

    return _invoke


@patch("graph.nodes.retrieve.faiss_lookup", return_value=[FAKE_CHUNK])
@patch("llm.client.get_llm_client")
def test_happy_path_pass_on_first_try(mock_get_client, mock_retrieve):
    mock_client = mock_get_client.return_value
    mock_client.invoke.side_effect = _mock_llm_response([
        "Refunds are processed within 30 business days.",  # generate
        '{"verdict": "PASS", "reasoning": "fully grounded", "missing_information": []}',  # critique
    ])

    result = run_query("What is the refund window?", max_retries=2)

    assert result["status"] == "GROUNDED"
    assert result["retry_count"] == 0
    assert len(result["trace"]) == 1


@patch("graph.nodes.retrieve.faiss_lookup", return_value=[FAKE_CHUNK])
@patch("llm.client.get_llm_client")
def test_retry_then_pass(mock_get_client, mock_retrieve):
    mock_client = mock_get_client.return_value
    mock_client.invoke.side_effect = _mock_llm_response([
        "Refunds take about a month, roughly.",  # generate (cycle 1)
        '{"verdict": "FAIL", "reasoning": "vague", "missing_information": ["exact days"]}',  # critique (cycle 1)
        "What is the exact refund window in business days?",  # rewrite
        "Refunds are processed within 30 business days.",  # generate (cycle 2)
        '{"verdict": "PASS", "reasoning": "grounded", "missing_information": []}',  # critique (cycle 2)
    ])

    result = run_query("refund window?", max_retries=2)

    assert result["status"] == "GROUNDED"
    assert result["retry_count"] == 1
    assert len(result["trace"]) == 2


@patch("graph.nodes.retrieve.faiss_lookup", return_value=[])
@patch("llm.client.get_llm_client")
def test_graceful_fallback_when_retries_exhausted(mock_get_client, mock_retrieve):
    mock_client = mock_get_client.return_value
    mock_client.invoke.side_effect = _mock_llm_response([
        "I cannot find this information.",
        '{"verdict": "FAIL", "reasoning": "no context", "missing_information": ["everything"]}',
        "refined query attempt",
    ])

    result = run_query("something totally unrelated to the KB", max_retries=1)

    assert result["status"] == "FALLBACK"
    assert "unable to find sufficient information" in result["answer"].lower()
    assert result["retry_count"] <= 2
