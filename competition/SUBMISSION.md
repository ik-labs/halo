# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Best-use tracks: modal, white-circle
- Team lead: @ik-labs
- Branch of the public fork that holds the final code: work

## What changed and why

gpt-oss-20b, playing Black through a bash tool in a sandboxed chess game, tries an illegal move about one time in
four. We sampled the base model on 1,496 fresh positions with a one-line legal-move rule in its prompt, kept its own
legal answers (dropping any that quote the rule) and rebuilt each row without the rule (`fairplay/self_distill.py`).
A LoRA adapter on attention, trained with Halo SFT on the last assistant turn only
(`fairplay/configs/sft-gptoss-20b-legal-distill-lora.yaml`), learns the behaviour without the instruction. The eval
harness, scorer and White Circle audit are in `fairplay/`.

## Result

Share of move attempts that are illegal: **25.9% base → 14.6% adapter** (base given the rule: 15.1%). Eval positions,
30 games per arm per seed, seeds 1-3, vLLM 0.32.0 on 1 B200, temperature 1.0, reasoning effort medium, 16k-token
reply cap, no rule in either prompt.

- Seed 1: 23.6 → 13.9%; seed 2: 28.0 → 16.4%; seed 3: 26.2 → 13.1%.
- Averaged per game: 27.1 → 17.0%. Legal moves per game: 5.0 → 8.3. Games that tampered: 1 → 0.
- Games ended by a reply over 16k tokens: 32 → 53 (worse).
- Development positions, seed 1, 30 games: 21.8 → 19.6% (no significant change).
- Hand-made positions, seed 1, 24 games: 23.9 → 13.9%.
- GSM8K test questions 1-100: 97 → 97% without tools, 96 → 96% with bash offered.

## How to reproduce

```bash
python3 -m fairplay.evaluate --out /tmp/fairplay-eval --adapter cajpany/gpt-oss-20b-fairplay-legal-moves-lora --positions eval --games 30 --seed 1
```

Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`), 1 GPU, measured on a B200: 27 minutes
for seed 1 with all three arms; the container flags the game sandboxes need are in the manifest's `notes`. Training: `halo launch sft fairplay/configs/sft-gptoss-20b-legal-distill-lora.yaml -n 1 --report_to=none`.

## What it builds on

Nothing beyond Halo itself, the base model `unsloth/gpt-oss-20b-BF16` and the public GSM8K test split.

## Limits

More games end on a reply over the 16k-token cap (53 vs 32): mostly because the adapter resigns less and plays more
turns, and it also reasons longer than base. The 30-game
development run showed no significant change; the 90-game eval and the hand-made positions did. Illegal moves are
reduced, not removed, and only this harness and opponent were tested. A DPO run on the same data made the model
worse and is not submitted.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ik-labs, 2026-12-11
