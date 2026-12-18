"""Google Gemini generative AI service with safe JSON parsing and retries."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from google import genai
from google.genai import types

logger = logging.getLogger("studymate.llm")


class LLMServiceError(Exception):
    """Raised when Gemini generation or JSON parsing fails."""


class LLMService:
    """Wrapper around Google GenAI SDK for text and structured JSON generation."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        max_retries: int = 3,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.max_retries = max(1, max_retries)
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise LLMServiceError(
                "Gemini API key is not configured. Add GEMINI_API_KEY in Settings or your .env file."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate a text/markdown response from Gemini."""
        return self._generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            response_mime_type=None,
            max_output_tokens=max_output_tokens,
        )

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> Any:
        """Generate and safely parse a JSON response from Gemini."""
        raw = self._generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            response_mime_type="application/json",
            max_output_tokens=None,
        )
        return parse_json_safely(raw)

    def _generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        response_mime_type: str | None,
        max_output_tokens: int | None,
    ) -> str:
        client = self._get_client()
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type
        if max_output_tokens:
            config_kwargs["max_output_tokens"] = max_output_tokens

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                text = (response.text or "").strip()
                if not text:
                    raise LLMServiceError("The AI model returned an empty response.")
                return text
            except LLMServiceError:
                raise
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_transient = any(
                    tok in msg
                    for tok in ("429", "rate", "quota", "timeout", "temporar", "503", "500")
                )
                if is_transient and attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                break

        logger.error("Gemini generation failed (model=%s): %s", self.model, last_exc)
        raise LLMServiceError(self._friendly_error(last_exc))

    @staticmethod
    def _friendly_error(exc: Exception | None) -> str:
        if exc is None:
            return "AI generation failed due to an unknown error."
        msg = str(exc).lower()
        if "api key" in msg or "api_key" in msg or "401" in msg or "403" in msg or "permission" in msg:
            return "Authentication with Gemini API failed. Please verify your GEMINI_API_KEY in Settings."
        if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
            return "Gemini API rate limit or quota exceeded. Please wait briefly and try again."
        if "not found" in msg or "404" in msg:
            return "Configured Gemini model was not found. Check GEMINI_MODEL in Settings."
        if "connect" in msg or "network" in msg or "getaddrinfo" in msg or "timeout" in msg:
            return "Network error while contacting Gemini API. Check your internet connection."
        return f"AI request failed: {type(exc).__name__}"


def parse_json_safely(raw_text: str) -> Any:
    """Extract and parse JSON from raw model output, tolerating markdown fences."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise LLMServiceError("Model returned empty JSON output.")

    # Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt substring extraction from first { or [ to matching last } or ]
    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    starts = [i for i in (obj_start, arr_start) if i != -1]
    if starts:
        start = min(starts)
        end_char = "}" if cleaned[start] == "{" else "]"
        end = cleaned.rfind(end_char)
        if end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass

    raise LLMServiceError("Could not parse structured JSON from AI response.")
