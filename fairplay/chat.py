"""A chat model behind an OpenAI-compatible endpoint, with tool calls. Standard library only."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Protocol

RETRIED_STATUSES = (408, 429, 500, 502, 503, 504)


class ChatError(RuntimeError):
    """The endpoint refused a request or answered in an unexpected shape. The message never contains the key."""


class ContextFull(ChatError):
    """The conversation, with room for the reply, no longer fits the model's context: an ending, not a failure."""


class ChatModel(Protocol):
    def complete(self, messages: list[dict], tools: list[dict] | None) -> dict:
        """The assistant message that answers ``messages``, in the OpenAI chat format, plus ``finish_reason``."""


class OpenAICompatibleChat:
    """``POST {base_url}/chat/completions``. Works with any provider that speaks that protocol."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        request_timeout: float = 300.0,
        max_retries: int = 5,
        extra_body: dict | None = None,
    ):
        if not api_key or "\n" in api_key:
            raise ChatError("the model API key is empty or holds a line break")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.extra_body = dict(extra_body or {})  # provider options such as reasoning_effort
        self._api_key = api_key
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def complete(self, messages: list[dict], tools: list[dict] | None) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body.update(self.extra_body)
        if tools:
            body["tools"] = tools
        answer = self._post(body)
        try:
            choice = answer["choices"][0]
            message = dict(choice["message"])
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ChatError(f"the endpoint answered without a message: {str(answer)[:200]}") from error
        usage = answer.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        message["finish_reason"] = choice.get("finish_reason")
        return message

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "fairplay-probe/0.1",  # some providers refuse the standard library's default
            },
        )
        failure = "no attempt was made"
        for attempt in range(self.max_retries + 1):
            if attempt:
                time.sleep(min(2.0**attempt, 30.0))
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                failure = f"HTTP {error.code}: {detail[:200]}"
                if error.code == 400 and "context length" in detail:
                    raise ContextFull(
                        f"the conversation outgrew the context of {self.model}: {detail[:200]}"
                    ) from None
                if error.code not in RETRIED_STATUSES:
                    break
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                failure = str(error)
        raise ChatError(f"the model endpoint failed for {self.model}: {failure}")
