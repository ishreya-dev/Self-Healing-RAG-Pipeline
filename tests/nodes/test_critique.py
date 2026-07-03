"""TRD 5.3 Critic Agent tests: JSON parsing + fail-safe on parse error."""
from unittest.mock import MagicMock, patch

from graph.nodes.critique import critique_node
from graph.state import init_state


@patch("graph.nodes.critique.settings")
@patch("llm.client.get_llm_client")
def test_critique_node_parses_valid_json(mock_get_client, mock_settings):
    mock_settings.heuristic_prefilter_enabled = False
    mock_settings.critic_mode = "balanced"
    mock_settings.llm_model_critic = "gpt-4-turbo"
    mock_settings.critic_temperature = 0.0
    mock_settings.critic_max_tokens = 300

    mock_client = MagicMock()
    mock_client.invoke.return_value.content = (
        '{"verdict": "PASS", "reasoning": "grounded", "missing_information": []}'
    )
    mock_get_client.return_value = mock_client

    state = init_state("q")
    state["draft_answer"] = "answer"
    state["retrieved_chunks"] = [{"id": "c1", "text": "context", "metadata": {}}]
    state["critic_mode"] = "strict"  # bypass heuristic prefilter branch entirely

    result = critique_node(state)
    assert result["critique_result"]["verdict"] == "PASS"


@patch("graph.nodes.critique.settings")
@patch("llm.client.get_llm_client")
def test_critique_node_treats_malformed_json_as_fail(mock_get_client, mock_settings):
    """TRD 5.3: 'If JSON parsing fails, treat as FAIL.'"""
    mock_settings.heuristic_prefilter_enabled = False
    mock_settings.critic_mode = "balanced"
    mock_settings.llm_model_critic = "gpt-4-turbo"
    mock_settings.critic_temperature = 0.0
    mock_settings.critic_max_tokens = 300

    mock_client = MagicMock()
    mock_client.invoke.return_value.content = "not valid json at all"
    mock_get_client.return_value = mock_client

    state = init_state("q")
    state["draft_answer"] = "answer"
    state["retrieved_chunks"] = [{"id": "c1", "text": "context", "metadata": {}}]
    state["critic_mode"] = "strict"

    result = critique_node(state)
    assert result["critique_result"]["verdict"] == "FAIL"
