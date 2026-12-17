"""HTTP clients for the conversation models."""

import json
import os
from urllib.request import Request, build_opener


class ModelError(Exception):
    """A download, startup, or inference failed."""


class ModelClient:
    def __init__(self, base_url, *, opener, api_key=None):
        self.base_url = base_url
        self.opener = opener
        self.api_key = api_key

    def open(self, path, payload=None, timeout=180):
        request = Request(self.base_url + path)
        if payload is not None:
            request.data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request.add_header("Content-Type", "application/json")
        if self.api_key is not None:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        return self.opener.open(request, timeout=timeout)


class OpenAIClient(ModelClient):
    model = "gpt-6.2-sol"
    context_size = 16_384  # Bound the amount of conversation history sent per reply.
    max_reply_tokens = 1_024  # Includes reasoning tokens.
    token_count_path = "/v1/responses/input_tokens"
    token_count_field = "input"
    completion_options = {
        "max_completion_tokens": max_reply_tokens,
        "reasoning_effort": "low",
        "store": False,
    }

    def __init__(self):
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ModelError("Set OPENAI_API_KEY to use GPT-6.2 Sol, or start with --local.")
        super().__init__("https://api.openai.com", opener=build_opener(), api_key=api_key)
