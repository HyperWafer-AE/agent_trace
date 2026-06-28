"""mini-swe-agent LiteLLM wrapper for strict vLLM OpenAI-compatible servers.

LiteLLM may preserve provider-specific fields from a previous response in the
assistant message history. vLLM validates incoming OpenAI chat messages strictly
and rejects those private fields on subsequent turns. This wrapper strips only
those transport artifacts before each request.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from minisweagent.models.litellm_model import LitellmModel


DROP_KEYS = {
    "provider_specific_fields",
    "refusal",
    "audio",
    "annotations",
}


def _clean_for_openai(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned = {}
        for key, value in obj.items():
            if key in DROP_KEYS:
                continue
            if value is None and key in {"function_call"}:
                continue
            cleaned[key] = _clean_for_openai(value)
        return cleaned
    if isinstance(obj, list):
        return [_clean_for_openai(item) for item in obj]
    return obj


class VLLMLitellmModel(LitellmModel):
    """Drop LiteLLM/vLLM response metadata before replaying chat history."""

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        messages = _clean_for_openai(deepcopy(messages))
        return super()._prepare_messages_for_api(messages)
