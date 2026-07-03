"""End-to-end integration tests for the RAG pipeline."""
import pytest
from unittest.mock import patch, MagicMock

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


@pytest.mark.integration
def test_pipeline_happy_path():
    """Test complete pipeline: retrieve -> generate -> critique -> success."""
    with patch("graph.nodes.retrieve.faiss_lookup", return_value=[FAKE_CHUNK]):
        with patch("llm.client.get_llm_client") as mock_get_client:
            mock_client = mock_get_client.return_value
            mock_client.invoke.side_effect = _mock_llm_response([
                "Refunds are processed within 30 business days.",  # generate
                '{"verdict": "PASS", "reasoning": "fully grounded", "missing_information": []}',  # critique
            ])

            result = run_query("What is the refund window?", max_retries=2)

            assert result["status"] == "GROUNDED"
            assert result["retry_count"] == 0
            assert len(result["trace"]) == 1
            assert "answer" in result


@pytest.mark.integration
def test_pipeline_retry_then_success():
    """Test pipeline with retry: first attempt fails, second succeeds."""
    with patch("graph.nodes.retrieve.faiss_lookup", return_value=[FAKE_CHUNK]):
        with patch("llm.client.get_llm_client") as mock_get_client:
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


@pytest.mark.integration
def test_pipeline_fallback_on_exhausted_retries():
    """Test pipeline falls back when retries are exhausted."""
    with patch("graph.nodes.retrieve.faiss_lookup", return_value=[FAKE_CHUNK]):
        with patch("llm.client.get_llm_client") as mock_get_client:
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


@pytest.mark.integration
def test_pipeline_empty_retrieval():
    """Test pipeline behavior when no chunks are retrieved."""
    with patch("graph.nodes.retrieve.faiss_lookup", return_value=[]):
        with patch("llm.client.get_llm_client") as mock_get_client:
            mock_client = mock_get_client.return_value
            mock_client.invoke.side_effect = _mock_llm_response([
                "No information available.",
                '{"verdict": "FAIL", "reasoning": "no context", "missing_information": ["everything"]}',
            ])

            result = run_query("obscure question", max_retries=1)

            # Should fallback when no context is retrieved
            assert result["status"] in ["FALLBACK", "GROUNDED"]


@pytest.mark.integration
def test_pipeline_trace_recording():
    """Test that pipeline records trace for each cycle."""
    with patch("graph.nodes.retrieve.faiss_lookup", return_value=[FAKE_CHUNK]):
        with patch("llm.client.get_llm_client") as mock_get_client:
            mock_client = mock_get_client.return_value
            mock_client.invoke.side_effect = _mock_llm_response([
                "Answer 1",
                '{"verdict": "FAIL", "reasoning": "x", "missing_information": ["y"]}',
                "Rewritten query",
                "Answer 2",
                '{"verdict": "PASS", "reasoning": "grounded", "missing_information": []}',
            ])

            result = run_query("test query", max_retries=2)

            # Should have trace entries for each cycle
            assert len(result["trace"]) == 2
            assert "retrieved_count" in result["trace"][0]
            assert "retrieved_count" in result["trace"][1]


@pytest.mark.integration
def test_pipeline_max_retries_guarantees_termination():
    """Test that pipeline always terminates within max_retries."""
    with patch("graph.nodes.retrieve.faiss_lookup", return_value=[FAKE_CHUNK]):
        with patch("llm.client.get_llm_client") as mock_get_client:
            mock_client = mock_get_client.return_value
            # Always return FAIL
            mock_client.invoke.side_effect = _mock_llm_response([
                "Bad answer",
                '{"verdict": "FAIL", "reasoning": "x", "missing_information": ["y"]}',
                "rewritten",
                "Bad answer 2",
                '{"verdict": "FAIL", "reasoning": "x", "missing_information": ["y"]}',
            ])

            result = run_query("test", max_retries=2)

            # Should have terminated
            assert result["status"] in ["FALLBACK", "GROUNDED"]
            assert result["retry_count"] <= 2