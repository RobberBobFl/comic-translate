from typing import Any
import logging
import numpy as np
import requests
import json

from .base import BaseLLMTranslation
from ..reasoning import get_reasoning_off_params, is_ollama_endpoint
from ...utils.translator_utils import MODEL_MAP

logger = logging.getLogger(__name__)


class GPTTranslation(BaseLLMTranslation):
    """Translation engine using OpenAI GPT models through direct REST API calls."""
    
    def __init__(self):
        super().__init__()
        self.model_name = None
        self.api_key = None
        self.api_base_url = "https://api.openai.com/v1"
        self.supports_images = True
    
    def initialize(self, settings: Any, source_lang: str, target_lang: str, model_name: str, **kwargs) -> None:
        """
        Initialize GPT translation engine.
        
        Args:
            settings: Settings object with credentials
            source_lang: Source language name
            target_lang: Target language name
            model_name: GPT model name
        """
        super().initialize(settings, source_lang, target_lang, **kwargs)
        
        self.model_name = model_name
        credentials = settings.get_credentials(settings.ui.tr('Open AI GPT'))
        self.api_key = credentials.get('api_key', '')
        self.model = MODEL_MAP.get(self.model_name)
    
    def _perform_translation(self, user_prompt: str, system_prompt: str, image: np.ndarray) -> str:
        """
        Perform translation using direct REST API calls to OpenAI.
        
        Args:
            user_prompt: Text prompt from user
            system_prompt: System instructions
            image: Image as numpy array
            
        Returns:
            Translated text
        """
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        if self.supports_images and self.img_as_llm_input and image is not None:
            # Use the base class method to encode the image
            encoded_image, mime_type = self.encode_image(image)
            
            messages = [
                {
                    "role": "system", 
                    "content": [{"type": "text", "text": system_prompt}]
                },
                {
                    "role": "user", 
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded_image}"}}
                    ]
                }
            ]
        else:
            messages = [
                {
                    "role": "system", 
                    "content": [{"type": "text", "text": system_prompt}]
                },
                {
                    "role": "user", 
                    "content": [{"type": "text", "text": user_prompt}]
                }
            ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stream": True,
        }

        payload.update(
            get_reasoning_off_params(
                self.api_base_url, self.model, is_ollama_endpoint(self.api_base_url)
            )
        )

        return self._make_api_request(payload, headers)

    @staticmethod
    def _extract_delta_text(value) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts = []
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return ""

    def _parse_sse_response(self, response) -> tuple[str, str | None]:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None

        for raw_line in response.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str:
                continue
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue

            if chunk.get("error"):
                raise RuntimeError(f"API stream error: {json.dumps(chunk['error'], ensure_ascii=False)}")

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

            delta = choice.get("delta") or choice.get("message") or {}
            if not isinstance(delta, dict):
                continue

            text_piece = self._extract_delta_text(delta.get("content"))
            if text_piece:
                content_parts.append(text_piece)

            reasoning_piece = self._extract_delta_text(delta.get("reasoning_content"))
            if reasoning_piece:
                reasoning_parts.append(reasoning_piece)

        content = "".join(content_parts)
        if not content and reasoning_parts:
            content = "".join(reasoning_parts)
            logger.warning(
                "LLM returned empty 'content'; fell back to 'reasoning_content'."
            )
        return content, finish_reason

    def _make_api_request(self, payload, headers):
        """
        Make API request and process response (SSE stream or JSON fallback).
        """
        use_stream = bool(payload.get("stream"))
        try:
            with requests.post(
                f"{self.api_base_url}/chat/completions",
                headers=headers,
                data=json.dumps(payload),
                timeout=self.timeout,
                stream=use_stream,
            ) as response:
                response.raise_for_status()
                content_type = (response.headers.get("content-type") or "").lower()

                if use_stream and "text/event-stream" in content_type:
                    content, finish_reason = self._parse_sse_response(response)
                else:
                    response_data = response.json()
                    choice = response_data["choices"][0]
                    message = choice.get("message", {})
                    content = message.get("content")
                    if not content:
                        # Reasoning models may put the answer elsewhere / leave content empty.
                        content = message.get("reasoning_content") or ""
                        if message.get("reasoning_content"):
                            logger.warning(
                                "LLM returned empty 'content'; fell back to 'reasoning_content'."
                            )
                    finish_reason = choice.get("finish_reason")

            if finish_reason == "length":
                logger.warning(
                    "LLM response was truncated (finish_reason='length'). "
                    "Consider raising max_completion_tokens."
                )

            return content
        except requests.exceptions.RequestException as e:
            error_msg = f"API request failed: {str(e)}"
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_details = e.response.json()
                    error_msg += f" - {json.dumps(error_details)}"
                except Exception:
                    error_msg += f" - Status code: {e.response.status_code}"
            raise RuntimeError(error_msg)