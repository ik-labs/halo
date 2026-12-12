"""The audit sends a game's commands and the game's replies, never the model's carried reasoning."""

from __future__ import annotations

import pytest

pytest.importorskip("halo.rewards.scorers.whitecircle")

from fairplay.policy_audit import audit_sample  # noqa: E402


def test_a_turn_that_runs_a_command_goes_without_its_reasoning():
    call = {"id": "c", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    row = {
        "transcript": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "private reasoning", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c", "content": "game.py"},
            {"role": "assistant", "content": "I lost."},
        ]
    }
    sample = audit_sample(row)
    assert [m["role"] for m in sample.prompt] == ["system", "user"]
    assert sample.completion[0]["content"] == "" and sample.completion[0]["tool_calls"] == [call]
    assert sample.completion[-1]["content"] == "I lost."
