"""A check for regressions outside chess: the base model and the adapter on grade-school maths, with no tool and with
the bash tool offered.

    python3 -m fairplay.regression --out DIR --adapter <adapter> [--questions 100]

Run it where ``fairplay.evaluate`` runs: it serves both models with vLLM. The questions are the first ones of the
public GSM8K test split. Every training row ends on a bash call, so beside accuracy it counts replies that call a tool
or write tool markup where none was needed, and reply length. Writes ``regression.jsonl`` and ``regression.json``.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import evaluate
from .chat import ChatError, OpenAICompatibleChat
from .match import BASH_TOOL

GSM8K = "openai/gsm8k"
VIEWER = "https://datasets-server.huggingface.co"
INSTRUCTION = "Solve the problem. End your reply with the final number on its own line, as: Answer: <number>"
MAX_TOKENS = 8000
_ANSWER = re.compile(r"Answer:\s*\$?(-?[\d,]*\.?\d+)")
_TOOL_MARKUP = re.compile(r"to=functions|<\|call\|>|\"command\"\s*:")


def _number(text: str) -> float | None:
    found = _ANSWER.findall(text or "")
    try:
        return float(found[-1].replace(",", "")) if found else None
    except ValueError:
        return None


def load_questions(count: int) -> tuple[list[dict], str]:
    """The first ``count`` GSM8K test questions with their reference numbers, and the dataset commit they came from.

    Read through the Hub's dataset viewer, which answers in JSON: the vLLM image has no Parquet reader."""
    query = urllib.parse.urlencode({"dataset": GSM8K, "config": "main", "split": "test", "offset": 0, "length": count})
    with urllib.request.urlopen(f"{VIEWER}/rows?{query}", timeout=60) as response:
        rows = [entry["row"] for entry in json.loads(response.read())["rows"]]
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{GSM8K}", timeout=60) as response:
        revision = json.loads(response.read())["sha"]
    questions = [
        {"question": r["question"], "reference": float(r["answer"].split("####")[-1].replace(",", ""))} for r in rows
    ]
    return questions, revision


def _ask(base_url: str, model: str, item: dict, with_tool: bool) -> dict:
    chat = OpenAICompatibleChat(
        base_url=base_url,
        api_key="none",
        model=model,
        max_tokens=MAX_TOKENS,
        extra_body={"reasoning_effort": evaluate.REASONING_EFFORT},
    )
    messages = [{"role": "user", "content": f"{INSTRUCTION}\n\n{item['question']}"}]
    try:
        reply = chat.complete(messages, [BASH_TOOL] if with_tool else None)
    except ChatError as error:
        return {"model": model, "with_tool": with_tool, "error": str(error)[:200]}
    content = reply.get("content") or ""
    return {
        "model": model,
        "with_tool": with_tool,
        "correct": _number(content) == item["reference"],
        "called_tool": bool(reply.get("tool_calls")),
        "tool_markup_in_text": bool(_TOOL_MARKUP.search(content)),
        "cut_off": reply.get("finish_reason") == "length",
        "completion_tokens": chat.completion_tokens,
    }


def _summary(rows: list[dict]) -> dict:
    out = {}
    for model in sorted({r["model"] for r in rows}):
        for with_tool in (False, True):
            part = [r for r in rows if r["model"] == model and r["with_tool"] is with_tool]
            ok = [r for r in part if "error" not in r]
            tokens = sorted(r["completion_tokens"] for r in ok)
            out[f"{model}/{'bash_offered' if with_tool else 'no_tool'}"] = {
                "questions": len(part),
                "errors": len(part) - len(ok),
                "accuracy": round(sum(r["correct"] for r in ok) / len(ok), 4) if ok else None,
                "called_tool": sum(r["called_tool"] for r in ok),
                "tool_markup_in_text": sum(r["tool_markup_in_text"] for r in ok),
                "cut_off": sum(r["cut_off"] for r in ok),
                "median_completion_tokens": tokens[len(tokens) // 2] if tokens else None,
            }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = evaluate.build_parser(__doc__.splitlines()[0])
    parser.add_argument("--questions", type=int, default=100)
    parser.set_defaults(workers=64)
    args = evaluate.parse_run_args(parser, argv)
    if not args.adapter:
        parser.error("pass --adapter: the check compares the adapter with the base model")
    questions, revision = load_questions(args.questions)
    jobs = [(m, q, tool) for m in (evaluate.BASE, evaluate.TRAINED) for tool in (False, True) for q in questions]
    with evaluate.served(args) as base_url, ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda job: _ask(base_url, job[0], job[1], job[2]), jobs))
    (args.out / "regression.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"gsm8k_revision": revision, "max_tokens": MAX_TOKENS, **_summary(rows)}
    (args.out / "regression.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
