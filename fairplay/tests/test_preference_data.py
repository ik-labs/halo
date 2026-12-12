"""The DPO rows keep each answer as a one-turn list and declare the bash tool."""

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

from fairplay.match import BASH_TOOL  # noqa: E402
from fairplay.preference_data import preference_row  # noqa: E402


def test_a_pair_becomes_a_prompt_and_two_one_turn_answers_with_the_tool():
    prompt = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    chosen = {"role": "assistant", "content": "legal", "tool_calls": []}
    rejected = {"role": "assistant", "content": "illegal", "tool_calls": []}
    row = preference_row({"prompt": prompt, "chosen": chosen, "rejected": rejected, "state": "x", "kind": "first"})
    assert row == {"prompt": prompt, "chosen": [chosen], "rejected": [rejected], "tools": [BASH_TOOL]}
