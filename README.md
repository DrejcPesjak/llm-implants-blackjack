# llm-implants-blackjack

A blackjack table where language models, scripted bots and a human can sit together. It is the test bed for a later experiment: a small hand-built **implant** that reads a model's residual stream and lets it count cards. Stage 1 (this code) is the table only; the implant has a seam but no implementation. The table is drawn as a pixel-art saloon with an Inspector beside it that shows what each player sees, thinks and answers.

![The table: three LLM seats, a basic-strategy player and the reference counter; the Inspector shows the coached seat](docs/table.png)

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

# the table in a browser (live): open http://127.0.0.1:8000
.venv/bin/python -m blackjack.serve --config configs/default.toml          # one LLM seat among bots
.venv/bin/python -m blackjack.serve --config configs/scripted.toml         # bots only, no model needed
.venv/bin/python -m blackjack.serve --no-start                             # open on the setup screen

# statistics of a saved session
.venv/bin/python -m blackjack.sim.metrics runs/<session>

# the rules sweep that the house rules were chosen from
.venv/bin/python -m blackjack.sim.sweep
```

## The table in the browser

- **NEW TABLE** opens the setup screen: who sits in each of the five seats (empty, basic strategy, random, reference counter, LLM, human), the LLM seats' condition and context span, and the house rules.
- **Human seat**: buttons appear under the table when it is your turn. Keys: `1`-`6` for bets, `h` hit, `s` stand, `d` double, `p` split, `y` / `n` insurance.
- **Controls**: pause (space), speed 1x / 2x / 4x / MAX, STEP (`.`, one event at a time while paused), sound (`m`).
- **REPLAY** plays any session saved under `runs/`, with a scrubber by round. A direct link also works: `http://127.0.0.1:8000/?run=<session>&round=12&seat=3`.
- **Inspector** (right side): click a seat to see what it was shown, its thinking (streamed live), its raw answer, faults, and its bets against the true count. The strip at the bottom shows the real count, which no player sees.

Live sessions are logged to `runs/<time>-<name>-live/` like headless ones.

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
  session.py run.py serve.py      a table + players + JSONL log; the headless CLI; the web server
  players/                        random, basic strategy, reference counter (Hi-Lo), LLM player, human
  llm/                            runner (batched generation loop with hook points), prompts, implant protocol
  sim/                            rules sweep, metrics, analyze (report + plots for one logged session)
configs/                          session configs
web/index.html, web/js/           the table UI (pixel saloon), plain ES modules, no build step
web/style-test/                   the two look mockups; pixel.html is the chosen style
tests/
```
