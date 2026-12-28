"""Boundary between the interviewer and whichever chat model serves it.

Everything above this module speaks in plain message dicts and tool schemas.
`ChatProvider` is the seam, and `OpenAICompatibleProvider` is its only
implementation: one HTTP POST per completion to a hosted model API.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol

from .settings import Settings


class ChatProvider(Protocol):
    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Return the model's next message (content and/or tool_calls)."""
        ...


class OpenAICompatibleProvider:
    """Chat completions over HTTPS, OpenAI wire format, stdlib only."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def endpoint(self) -> str:
        return self.settings.base_url.rstrip("/") + "/chat/completions"

    def build_payload(self, messages: list[dict], tools: list[dict] | None) -> dict:
        # Some providers reject requests ending with a model turn
        # (HTTP 400 "Requests ending with a model turn are not
        # supported"); a trailing system message after an assistant
        # reply still leaves the model turn last. Guarantee the wire
        # history ends with a user or tool turn.
        if messages and messages[-1].get("role") not in ("user", "tool"):
            messages = [*messages, {"role": "user",
                                    "content": "Please continue."}]
        payload: dict = {"model": self.settings.model, "messages": messages,
                         "temperature": 0}
        if tools:
            payload["tools"] = tools
        return payload

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        self.settings.require_key()
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(self.build_payload(messages, tools)).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.settings.api_key}",
                     "User-Agent": "structured-interviewer/1.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout_seconds) as resp:
                body = json.loads(resp.read())
        except urllib.error.HTTPError as err:  # 401 bad key, 404 bad URL/model, 429 quota
            detail = err.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"model API returned HTTP {err.code}: {detail}") from None
        except urllib.error.URLError as err:
            raise RuntimeError(f"cannot reach model API at {self.endpoint}: {err.reason}") from None
        message = body["choices"][0]["message"]
        reply: dict = {"role": "assistant", "content": message.get("content")}
        if message.get("tool_calls"):
            reply["tool_calls"] = message["tool_calls"]
        return reply
