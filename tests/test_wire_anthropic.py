"""The Anthropic wire sends Claude's replies back as Claude sent them."""

from __future__ import annotations

import asyncio

import pytest
from anthropic.types import Message
from gameplay_agent.providers.base import (
    ChatRequest,
    ModelRefusedError,
    ToolOutcome,
    ToolResultsTurn,
    ToolTurnResult,
    Turn,
    UserTurn,
)
from gameplay_agent.providers.wire_anthropic import AnthropicWire

_THINKING = {"type": "thinking", "thinking": "", "signature": "sig-1"}
_PRESS = {"type": "tool_use", "id": "call-1", "name": "press", "input": {"key": "q"}}


class _Messages:
    def __init__(self, reply: Message) -> None:
        self.reply = reply
        self.sent: list[dict[str, object]] = []

    async def create(self, **request: object) -> Message:
        self.sent.append(request)
        return self.reply


class _Client:
    def __init__(self, reply: Message) -> None:
        self.messages = _Messages(reply)


def _reply(content: list[dict[str, object]], stop_reason: str) -> Message:
    return Message.model_validate(
        {
            "id": "msg-1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )


def _wire(reply: Message) -> tuple[AnthropicWire, _Messages]:
    wire = AnthropicWire("claude-haiku-5-5", api_key="test")
    client = _Client(reply)
    wire.client = client  # pyright: ignore[reportAttributeAccessIssue]
    return wire, client.messages


def _turn(wire: AnthropicWire, *turns: Turn) -> ToolTurnResult:
    request = ChatRequest(system=(), turns=turns, max_tokens=1536, temperature=None)
    return asyncio.run(wire.tool_turn(request, []))


def test_a_reply_goes_back_with_its_thinking_unchanged() -> None:
    """Claude refuses a tool result whose call lost the thinking before it."""
    wire, messages = _wire(_reply([_THINKING, _PRESS], "tool_use"))
    first = _turn(wire, UserTurn("go"))
    results = ToolResultsTurn((ToolOutcome("call-1", success=True, detail="pressed"),))
    _ = _turn(wire, UserTurn("go"), first.as_turn(), results)
    sent = messages.sent[-1]["messages"]
    assert isinstance(sent, list) and sent[1] == {
        "role": "assistant",
        "content": [_THINKING, _PRESS],
    }


def test_a_refusal_is_reported_as_one() -> None:
    wire, _messages = _wire(_reply([], "refusal"))
    with pytest.raises(ModelRefusedError):
        _turn(wire, UserTurn("go"))
