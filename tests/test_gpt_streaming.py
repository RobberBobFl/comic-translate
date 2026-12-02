import json
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.translation.llm.custom import CustomTranslation
from modules.translation.llm.gpt import GPTTranslation


def _make_sse_response(lines: list[bytes], content_type: str = "text/event-stream"):
    resp = mock.MagicMock()
    resp.__enter__ = mock.Mock(return_value=resp)
    resp.__exit__ = mock.Mock(return_value=False)
    resp.raise_for_status = mock.Mock()
    resp.headers = {"content-type": content_type}
    resp.iter_lines = mock.Mock(return_value=iter(lines))
    return resp


def _make_json_response(payload: dict, content_type: str = "application/json"):
    resp = mock.MagicMock()
    resp.__enter__ = mock.Mock(return_value=resp)
    resp.__exit__ = mock.Mock(return_value=False)
    resp.raise_for_status = mock.Mock()
    resp.headers = {"content-type": content_type}
    resp.json = mock.Mock(return_value=payload)
    return resp


def test_sse_streaming_assembles_json_and_ignores_reasoning():
    sse_lines = [
        b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"think step 1"}}]}',
        b"",
        b'data: {"choices":[{"index":0,"delta":{"content":"{\\"block_0\\": \\""}}]}',
        b'data: {"choices":[{"index":0,"delta":{"content":"\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82\\"}"},"finish_reason":"stop"}]}',
        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20}}',
        b"data: [DONE]",
    ]
    engine = GPTTranslation()
    engine.api_base_url = "http://127.0.0.1:4000/v1"

    with mock.patch("modules.translation.llm.gpt.requests.post", return_value=_make_sse_response(sse_lines)) as post_mock:
        result = engine._make_api_request({"model": "gpt-6.1-terra:pearl", "stream": True}, {})

    assert result == '{"block_0": "Привет"}'
    assert json.loads(result) == {"block_0": "Привет"}
    assert post_mock.call_args.kwargs["stream"] is True


def test_sse_streaming_falls_back_to_reasoning_when_content_empty():
    sse_lines = [
        b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"{\\"block_0\\": \\"ok\\"}"}}]}',
        b"data: [DONE]",
    ]
    engine = GPTTranslation()
    with mock.patch("modules.translation.llm.gpt.requests.post", return_value=_make_sse_response(sse_lines)):
        result = engine._make_api_request({"model": "x", "stream": True}, {})

    assert result == '{"block_0": "ok"}'


def test_non_sse_json_response_still_works():
    payload = {
        "choices": [
            {"index": 0, "message": {"content": '{"block_0": "hi"}'}, "finish_reason": "stop"}
        ]
    }
    engine = GPTTranslation()
    with mock.patch("modules.translation.llm.gpt.requests.post", return_value=_make_json_response(payload)):
        result = engine._make_api_request({"model": "x", "stream": True}, {})

    assert result == '{"block_0": "hi"}'


def test_sse_stream_error_raises_runtime_error():
    sse_lines = [
        b'data: {"error":{"message":"upstream failure"}}',
    ]
    engine = GPTTranslation()
    with mock.patch("modules.translation.llm.gpt.requests.post", return_value=_make_sse_response(sse_lines)):
        with pytest.raises(RuntimeError, match="upstream failure"):
            engine._make_api_request({"model": "x", "stream": True}, {})


def test_custom_translation_sets_600s_timeout_and_stream_payload():
    settings = SimpleNamespace(
        get_llm_settings=lambda: {"image_input_enabled": False, "system_prompt": "", "context_window": 4},
        get_credentials=lambda _key: {"api_key": "k", "model": "gpt-6.1-terra:pearl", "api_url": "http://127.0.0.1:4000/v1"},
        ui=SimpleNamespace(tr=lambda x: x),
    )
    engine = CustomTranslation()
    engine.initialize(settings, "English", "Russian", "Custom")
    assert engine.timeout == 600

    with mock.patch("modules.translation.llm.gpt.get_reasoning_off_params", return_value={}), \
         mock.patch("modules.translation.llm.gpt.requests.post", return_value=_make_sse_response([b"data: [DONE]"])) as post_mock:
        engine._perform_translation("hello", "sys", None)

    sent_payload = json.loads(post_mock.call_args.kwargs["data"])
    assert sent_payload["stream"] is True
    assert post_mock.call_args.kwargs["timeout"] == 600
