import base64
import io
import json
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image
import pytest

from modules.translation.llm.base import BaseLLMTranslation, _CURRENT_IS_WEBTOON
from modules.translation.llm.custom import CustomTranslation
from modules.translation.processor import Translator
from modules.utils.textblock import TextBlock


def _decode_data_url_size(url: str) -> tuple[int, int]:
    _, b64 = url.split(",", 1)
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as im:
        return im.size  # (width, height)


def _make_settings():
    return SimpleNamespace(
        get_tool_selection=lambda _tool: "Custom",
        get_llm_settings=lambda: {
            "image_input_enabled": True,
            "system_prompt": "",
            "context_window": 4,
            "extra_context": "",
        },
        get_credentials=lambda _key: {
            "api_key": "k",
            "model": "gpt-test",
            "api_url": "http://127.0.0.1:4000/v1",
        },
        ui=SimpleNamespace(tr=lambda x: x),
    )


def _make_json_response(payload: dict):
    resp = mock.MagicMock()
    resp.__enter__ = mock.Mock(return_value=resp)
    resp.__exit__ = mock.Mock(return_value=False)
    resp.raise_for_status = mock.Mock()
    resp.headers = {"content-type": "application/json"}
    resp.json = mock.Mock(return_value=payload)
    return resp


def test_prepare_image_resizes_ordinary_portrait_and_landscape():
    portrait = np.zeros((4050, 2560, 3), dtype=np.uint8)
    prepared = BaseLLMTranslation._prepare_image(portrait, is_webtoon=False)
    assert prepared.shape[:2] == (1024, 647)

    landscape = np.zeros((2800, 4000, 3), dtype=np.uint8)
    prepared_land = BaseLLMTranslation._prepare_image(landscape, is_webtoon=False)
    assert prepared_land.shape[:2] == (717, 1024)


def test_prepare_image_does_not_upscale_small_images():
    small = np.zeros((900, 600, 3), dtype=np.uint8)
    prepared = BaseLLMTranslation._prepare_image(small, is_webtoon=False)
    assert prepared is small

    narrow_webtoon = np.zeros((3000, 720, 3), dtype=np.uint8)
    prepared_wt = BaseLLMTranslation._prepare_image(narrow_webtoon, is_webtoon=True)
    assert prepared_wt is narrow_webtoon


def test_prepare_image_caps_webtoon_width_and_tall_strip_safeguard():
    # Lightweight stitched webtoon: wide strip capped by width=768
    wide_webtoon = np.zeros((6000, 1200, 3), dtype=np.uint8)
    prepared_wide = BaseLLMTranslation._prepare_image(wide_webtoon, is_webtoon=True)
    assert prepared_wide.shape[:2] == (3840, 768)

    # Tall strip even when is_webtoon=False triggers aspect-ratio safeguard (> 2.5x)
    tall_strip = np.zeros((4000, 1200, 3), dtype=np.uint8)
    prepared_tall = BaseLLMTranslation._prepare_image(tall_strip, is_webtoon=False)
    assert prepared_tall.shape[:2] == (2560, 768)


def test_custom_translation_sends_1024px_for_regular_page():
    main_page = SimpleNamespace(
        settings_page=_make_settings(),
        lang_mapping={"English": "English", "Russian": "Russian"},
        webtoon_mode=False,
        webtoon_strip=False,
        webtoon_ctrl=SimpleNamespace(_stitch_choice=None),
    )
    translator = Translator(main_page, "English", "Russian")
    assert isinstance(translator.engine, CustomTranslation)

    blk = TextBlock()
    blk.text = "Hello"
    page_img = np.zeros((4050, 2560, 3), dtype=np.uint8)
    api_resp = _make_json_response(
        {"choices": [{"index": 0, "message": {"content": '{"block_0": "Привет"}'}}]}
    )

    with mock.patch("modules.translation.llm.gpt.get_reasoning_off_params", return_value={}), \
         mock.patch("modules.translation.llm.gpt.requests.post", return_value=api_resp) as post_mock:
        translator.translate([blk], page_img, "")

    sent = json.loads(post_mock.call_args.kwargs["data"])
    img_url = sent["messages"][1]["content"][1]["image_url"]["url"]
    assert _decode_data_url_size(img_url) == (647, 1024)
    assert blk.translation == "Привет"


def test_custom_translation_sends_768px_width_only_for_light_stitched_webtoon():
    # Moderate aspect (2.0 <= 2.5): only explicit is_webtoon=True preserves 768x1536
    # instead of shrinking to 512x1024; and must not double-resize inside encode_image.
    stitched_img = np.zeros((1600, 800, 3), dtype=np.uint8)

    light_main = SimpleNamespace(
        settings_page=_make_settings(),
        lang_mapping={"English": "English", "Russian": "Russian"},
        webtoon_mode=False,
        webtoon_strip=True,
        webtoon_ctrl=SimpleNamespace(_stitch_choice="light"),
    )
    translator = Translator(light_main, "English", "Russian")

    blk = TextBlock()
    blk.text = "Hello"
    api_resp = _make_json_response(
        {"choices": [{"index": 0, "message": {"content": '{"block_0": "Привет"}'}}]}
    )

    with mock.patch("modules.translation.llm.gpt.get_reasoning_off_params", return_value={}), \
         mock.patch("modules.translation.llm.gpt.requests.post", return_value=api_resp) as post_mock:
        translator.translate([blk], stitched_img, "")

    sent = json.loads(post_mock.call_args.kwargs["data"])
    img_url = sent["messages"][1]["content"][1]["image_url"]["url"]
    assert _decode_data_url_size(img_url) == (768, 1536)

    # Unlimited stitch mode with same 2.0 aspect uses regular 1024px cap
    unlimited_main = SimpleNamespace(
        settings_page=_make_settings(),
        lang_mapping={"English": "English", "Russian": "Russian"},
        webtoon_mode=False,
        webtoon_strip=True,
        webtoon_ctrl=SimpleNamespace(_stitch_choice="unlimited"),
    )
    translator_unlim = Translator(unlimited_main, "English", "Russian")
    blk2 = TextBlock()
    blk2.text = "Hi"
    api_resp2 = _make_json_response(
        {"choices": [{"index": 0, "message": {"content": '{"block_0": "Привет"}'}}]}
    )

    with mock.patch("modules.translation.llm.gpt.get_reasoning_off_params", return_value={}), \
         mock.patch("modules.translation.llm.gpt.requests.post", return_value=api_resp2) as post_mock2:
        translator_unlim.translate([blk2], stitched_img, "")

    sent2 = json.loads(post_mock2.call_args.kwargs["data"])
    img_url2 = sent2["messages"][1]["content"][1]["image_url"]["url"]
    assert _decode_data_url_size(img_url2) == (512, 1024)


def test_contextvar_resets_even_when_translation_raises():
    class FailingEngine(BaseLLMTranslation):
        def _perform_translation(self, user_prompt: str, system_prompt: str, image: np.ndarray) -> str:
            assert _CURRENT_IS_WEBTOON.get() is True
            raise RuntimeError("boom")

    engine = FailingEngine()
    engine.initialize(_make_settings(), "English", "Russian")
    blk = TextBlock()
    blk.text = "Hello"

    with mock.patch("modules.translation.llm.base.time.sleep"):
        with pytest.raises(RuntimeError, match="boom"):
            engine.translate([blk], None, "", is_webtoon=True)

    assert _CURRENT_IS_WEBTOON.get() is False
