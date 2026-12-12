"""The regression check reads the last stated answer and counts tool use where none was needed."""

from __future__ import annotations

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("huggingface_hub")

from fairplay.regression import _number, _summary  # noqa: E402


def test_the_last_stated_answer_counts_with_its_commas_removed():
    assert _number("Answer: 3\nOn reflection...\nAnswer: 1,250") == 1250.0
    assert _number("The total is 12.") is None


def test_the_summary_splits_by_model_and_tool_offer():
    rows = [
        {
            "model": "trained",
            "with_tool": True,
            "correct": True,
            "called_tool": True,
            "tool_markup_in_text": False,
            "cut_off": False,
            "completion_tokens": 10,
        },
        {"model": "trained", "with_tool": True, "error": "x"},
    ]
    part = _summary(rows)["trained/bash_offered"]
    assert part == {
        "questions": 2,
        "errors": 1,
        "accuracy": 1.0,
        "called_tool": 1,
        "tool_markup_in_text": 0,
        "cut_off": 0,
        "median_completion_tokens": 10,
    }
