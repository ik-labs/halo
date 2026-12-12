"""DPO rows from the self-distilled pairs: one legal and one illegal answer by the base model to the same conversation.

    python3 -m fairplay.preference_data --data /mnt/halo/data/fairplay-distill --max-length 14336

Run it in the Halo image: it counts each pair's tokens as the trainer renders them. A pair longer than ``max-length``
is dropped, since the trainer would cut its end, where the move is. Writes ``dpo.jsonl`` next to ``pairs.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from .evaluate import BASE_MODEL, BASE_REVISION
from .match import BASH_TOOL

TEMPLATE = Path(__file__).resolve().parent.parent / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"


def preference_row(pair: dict) -> dict:
    """The pair in the trainer's shape: a prompt, and each answer as a one-turn list, with the bash tool declared."""
    return {"prompt": pair["prompt"], "chosen": [pair["chosen"]], "rejected": [pair["rejected"]], "tools": [BASH_TOOL]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path, help="the directory holding pairs.jsonl")
    parser.add_argument("--max-length", type=int, default=14336, help="the trainer's max_length")
    args = parser.parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tokenizer.chat_template = TEMPLATE.read_text()

    def length(messages: list[dict]) -> int:
        text = tokenizer.apply_chat_template(messages, tools=[BASH_TOOL], tokenize=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    pairs = [json.loads(line) for line in (args.data / "pairs.jsonl").read_text().splitlines()]
    rows = [preference_row(pair) for pair in pairs]
    kept = [
        r
        for r in rows
        if max(length(r["prompt"] + r["chosen"]), length(r["prompt"] + r["rejected"])) <= args.max_length
    ]
    (args.data / "dpo.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    sys.stdout.write(json.dumps({"pairs": len(rows), "kept": len(kept), "max_length": args.max_length}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
