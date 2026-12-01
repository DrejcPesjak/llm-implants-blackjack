# llm-implants-blackjack

A blackjack table where language models, scripted bots and a human can sit together. It is the test bed for a later experiment: a small hand-built **implant** that reads a model's residual stream and lets it count cards. Stage 1 (this code) is the table only; the implant has a seam but no implementation.

- `PLAN.md`: the full stage-1 plan and what has been built.
- `CONTEXT.md`: glossary of the project's terms.
- `RESULTS.md`: measured numbers from the runs so far.

## Setup

The project venv sits on top of the shared `~/venvs/ml` venv (torch, transformers, bitsandbytes come from there); only the web libraries are installed locally.

```bash
uv venv --python 3.12 .venv
echo "import site; site.addsitedir('$HOME/venvs/ml/lib/python3.12/site-packages')" \
  > .venv/lib/python3.12/site-packages/_ml_global.pth
uv pip install --python .venv/bin/python --no-deps -r requirements.txt
```

The model is `Qwen/Qwen3-4B`, loaded in 4-bit from the Hugging Face cache (about 3.1 GB of VRAM).

## Running

All commands from the repo root with `PYTHONPATH=src`.

```bash
# tests
.venv/bin/python -m pytest -q

# a headless session; writes runs/<time>-<name>/events.jsonl and prints a summary
.venv/bin/python -m blackjack.run --config configs/scripted.toml --rounds 1000   # bots only, instant
.venv/bin/python -m blackjack.run --config configs/default.toml --rounds 10      # one LLM seat
.venv/bin/python -m blackjack.run --config configs/conditions.toml               # three LLM setups + counter

# statistics of a saved session
.venv/bin/python -m blackjack.sim.metrics runs/<session>

# the rules sweep that the house rules were chosen from
.venv/bin/python -m blackjack.sim.sweep
```

## Changing the table by hand

Edit `configs/default.toml`: house rules are in `[rules]` (decks, share of the shoe dealt, blackjack payout, bet ladder, bankroll, ...) and each player is one `[[seat]]` block (`kind` = `basic`, `random`, `counter`, `llm`; LLM seats also take `condition`, `context_span`, `thinking`). Add or delete blocks to change the number of players.

For a single run, override on the command line instead:

```bash
.venv/bin/python -m blackjack.run --config configs/default.toml \
  --set rules.decks=6 --set rules.penetration=0.5 --set seat.3.condition=coached --set model.max_think=1024
```

## Layout

```
src/blackjack/
  cards.py rules.py engine.py     the game; players are asked through a generator, everything is an event
  session.py run.py               a table + players + JSONL log; the headless CLI
  players/                        random, basic strategy, reference counter (Hi-Lo), LLM player
  llm/                            runner (batched generation loop with hook points), prompts, implant protocol
  sim/                            rules sweep, metrics
configs/                          session configs
web/style-test/                   the two look mockups; pixel.html is the chosen style
tests/
```
