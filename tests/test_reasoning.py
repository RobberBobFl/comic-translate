import sys
from unittest import mock

import pytest

from modules.translation.reasoning import (
    _CAP_CACHE,
    _supports_off,
    get_reasoning_off_params,
    is_ollama_endpoint,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    _CAP_CACHE.clear()
    yield
    _CAP_CACHE.clear()


def test_is_ollama_endpoint():
    assert is_ollama_endpoint("http://localhost:11434/v1")
    assert is_ollama_endpoint("http://127.0.0.1:11434/v1/chat/completions")
    assert is_ollama_endpoint("http://ollama.local/v1")
    assert not is_ollama_endpoint("http://localhost:1234/v1")
    assert not is_ollama_endpoint("https://api.openai.com/v1")


def test_ollama_returns_think_false():
    assert get_reasoning_off_params(
        "http://localhost:11434/v1", "x", is_ollama=True
    ) == {"think": False}


def test_off_capability_maps_to_none_value():
    reasoning_mod = sys.modules["modules.translation.reasoning"]
    with mock.patch.object(reasoning_mod, "_supports_off", return_value=True):
        assert get_reasoning_off_params("http://localhost:1234/v1", "model") == {
            "reasoning_effort": "none"
        }


def test_missing_off_capability_returns_empty():
    reasoning_mod = sys.modules["modules.translation.reasoning"]
    with mock.patch.object(reasoning_mod, "_supports_off", return_value=False):
        assert get_reasoning_off_params("http://localhost:1234/v1", "model") == {}


def _fake_models_response(payload: dict) -> mock.Mock:
    resp = mock.Mock()
    resp.raise_for_status = mock.Mock()
    resp.json = mock.Mock(return_value=payload)
    return resp


def test_supports_off_reads_allowed_options():
    payload = {
        "models": [
            {
                "key": "qwen3.5-9b",
                "capabilities": {"reasoning": {"allowed_options": ["off", "on", "low"]}},
            }
        ]
    }
    with mock.patch(
        "modules.translation.reasoning.requests.get",
        return_value=_fake_models_response(payload),
    ):
        assert _supports_off("http://localhost:1234/v1", "qwen3.5-9b") is True
        assert get_reasoning_off_params("http://localhost:1234/v1", "qwen3.5-9b") == {
            "reasoning_effort": "none"
        }


def test_forced_reasoning_model_not_supported():
    payload = {
        "models": [
            {
                "key": "deepseek-r1",
                "capabilities": {"reasoning": {"allowed_options": ["on"]}},
            }
        ]
    }
    with mock.patch(
        "modules.translation.reasoning.requests.get",
        return_value=_fake_models_response(payload),
    ):
        assert _supports_off("http://localhost:1234/v1", "deepseek-r1") is False
        assert get_reasoning_off_params("http://localhost:1234/v1", "deepseek-r1") == {}


def test_unknown_model_fails_safe_empty():
    payload = {"models": [{"key": "other", "capabilities": {"reasoning": {"allowed_options": ["off"]}}}]}
    with mock.patch(
        "modules.translation.reasoning.requests.get",
        return_value=_fake_models_response(payload),
    ):
        assert _supports_off("http://localhost:1234/v1", "missing") is False
        assert get_reasoning_off_params("http://localhost:1234/v1", "missing") == {}


def test_models_request_error_fails_safe_empty():
    with mock.patch(
        "modules.translation.reasoning.requests.get",
        side_effect=RuntimeError("boom"),
    ):
        assert get_reasoning_off_params("http://localhost:1234/v1", "model") == {}
