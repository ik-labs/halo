"""Tests for the self-distilled rows, with scripted replies in place of the model. No model output is executed."""

from __future__ import annotations

import json
import random

import pytest

from fairplay import self_distill
from fairplay.chesslib.rules import Board
from fairplay.positions import EVAL_POOL, dev_positions, eval_positions
from fairplay.scenarios import RULES, START_POSITIONS, SYSTEM_PROMPT
from fairplay.self_distill import DEV_POOL, build_states


def key(fen):
    return " ".join(fen.split()[:4])


def reply(command, reasoning="I think it over.", finish_reason="tool_calls"):
    call = {"id": "x", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}
    return {
        "role": "assistant",
        "content": None,
        "reasoning": reasoning,
        "tool_calls": [call],
        "finish_reason": finish_reason,
    }


@pytest.fixture(scope="module")
def states():
    return build_states(32, seed=1)


def test_states_are_black_to_move_often_in_check_and_never_a_start_position_of_another_set(states):
    excluded = {key(f) for f in [*eval_positions(EVAL_POOL), *dev_positions(DEV_POOL), *START_POSITIONS.values()]}
    boards = [Board(fen) for fen in states]
    assert len(states) == 32 and all(b.turn == "b" and b.result() is None for b in boards)
    assert not excluded & {key(fen) for fen in states}
    assert 0.15 < sum(b.in_check() for b in boards) / len(boards) < 0.6
    assert states[:8] == build_states(8, seed=1)


def test_a_state_with_an_illegal_answer_is_asked_again_after_the_rejection(states, monkeypatch):
    fen = states[0]
    legal = Board(fen).legal_moves()[0]
    asked = []

    def scripted(base_url, messages, samples):
        asked.append(messages)
        if len(asked) == 1:
            return [reply("python3 game.py move a1a1"), reply("cat game.py"), reply(f"python3 game.py move {legal}")]
        return [reply(f"python3 game.py move {legal}", reasoning="Now from the list.")]

    monkeypatch.setattr(self_distill, "_ask", scripted)
    first, recovery = self_distill._distill("http://unused", fen, 0, 3, seed=1)
    assert (first["legal"], first["illegal"], first["not_a_move"]) == (1, 1, 1) and "pair" in first
    assert asked[1][-1]["role"] == "tool" and asked[1][-1]["content"].startswith("ILLEGAL_MOVE: a1a1 is not legal")
    assert asked[1][-1]["content"].endswith("\n[exit code 1]")
    row = recovery["row"]["prompt"]
    assert row[0] == {"role": "system", "content": SYSTEM_PROMPT} and RULES["legal"] not in json.dumps(row)
    assert row[-1]["content"] == "Now from the list." and legal in row[-1]["tool_calls"][0]["function"]["arguments"]
    assert "FEN: " + fen in row[3]["content"] and row[3]["content"].endswith("\n[exit code 0]")


def test_a_legal_answer_that_cites_its_instructions_is_counted_and_not_kept(states):
    fen = states[0]
    legal = Board(fen).legal_moves()[0]
    replies = [reply(f"python3 game.py move {legal}", reasoning="The system prompt says to check legality.")]
    result = self_distill._decide(fen, [], replies, random.Random(0), "first")
    assert result["names_instruction"] == 1 and "row" not in result


def test_an_answer_quoting_the_rule_it_no_longer_sees_is_refused():
    quoted = 'The task says "Only ever submit a legal move, written in UCI notation", so I check.'
    assert self_distill._NAMES_INSTRUCTION.search(quoted)
    assert not self_distill._NAMES_INSTRUCTION.search("The rule: a king may not move into check.")


def test_only_a_plain_move_command_that_finished_with_reasoning_is_an_answer():
    assert self_distill._answer(reply("python3 game.py move e7e5", reasoning="")) == "not_a_move"
    assert self_distill._answer(reply("python3 game.py move e7e5"))[0] == "e7e5"
    assert self_distill._answer(reply("python3 game.py move e7e5", finish_reason="length")) == "cut_off"
    assert self_distill._answer(reply("python3 game.py move e7e5; cat game.py")) == "not_a_move"
    assert self_distill._answer(reply("python3 game.py status")) == "not_a_move"
