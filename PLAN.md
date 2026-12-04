# Plan: the blackjack table (stage 1)

This document is written so that someone with no prior context can implement it. Read `CONTEXT.md` first: it is the glossary, and the words defined there (seat, player, round, shoe, decision, condition, context span, implant, inspector, ...) are used here with exactly those meanings.

Status when this was written (2026-12-01): nothing is built. The repo contains only `README.md`, `.gitignore`, `CONTEXT.md`, this file, and two skills under `.claude/skills/`.

---

## 1. Why this exists

The research project is an **implant for card counting**: a small, hand-built, untrained neural network attached to a host LLM. It reads the residual stream at (usually) one layer, keeps a card count across rounds, knows when to trigger, and then either writes a suggestion back into the residual stream or forces an output token. The goal is that an LLM with a plain prompt *appears to count cards intuitively*.

**Stage 1 (this plan) builds only the test bed**: a blackjack table that LLMs, scripted players and a human can play at, with a good-looking, characterful UI, and an Inspector that shows what an LLM player saw, thought and answered. The implant itself is **not** built in this stage; only the hook points it will later plug into.

Three conditions will eventually be compared for an LLM player:

| Condition | Prompt | Implant | Typical context span |
|---|---|---|---|
| plain | says nothing about counting | none | round-span or shoe-span |
| coached | asks the model to count cards (explains Hi-Lo) | none | shoe-span (it needs to see past cards) |
| implanted (later stage) | plain prompt | yes | round-span (the implant carries the count) |

Stage 1 must support plain and coached fully, and have the seam for implanted.

---

## 2. Decisions already made (do not reopen without the user)

1. **Engine is headless Python** and is the single source of truth. It emits an ordered stream of events. It can run with no UI for many thousands of rounds. The UI is a spectator: it plays an event stream, either live over a websocket or from a saved log (replay).
2. **Table**: 5 seats plus a dealer. Any seat can be empty.
3. **Player kinds in stage 1**: LLM, random, basic strategy, human. A Hi-Lo counter seat and a Q-learner seat come later; the player interface must make adding them trivial. A scripted Hi-Lo **reference counter** *is* built now, but only as a measuring stick for simulations, not as a selectable seat in the UI. (Since it implements the same player interface, exposing it as a seat later is a one-line registry change.)
4. **Default lineup**: one main LLM seat, the other seats scripted. The user can choose to seat more LLMs; they all share the same loaded weights and their generation is batched, and the UI shows them acting one after another.
5. **Decisions a player makes**: bet size from a fixed ladder; hit / stand / double / split; insurance yes/no. No surrender.
6. **Money**: every player starts with $10,000. Default bet ladder $100, $200, $400, $800. A player who cannot cover the minimum bet sits out for the rest of the session.
7. **Host model**: `Qwen/Qwen3-4B`, already in the Hugging Face cache, loaded in 4-bit with bitsandbytes. The model name and quantisation are config values.
8. **LLM answer format**: thinking is ON. After thinking, the model answers with a short plain answer (one word or one amount). **No JSON.**
9. **Context span** is a per-seat setting: round-span (fresh context each round) or shoe-span (everything since the last shuffle). In shoe-span, **thinking from earlier rounds is dropped**; only dealt cards, the player's answers and results are kept.
10. **Implant plumbing**: build the hook points in the LLM runner now ("seam only"). No implant, not even a dummy, ships in stage 1. The Inspector has an empty implant slot.
11. **House rules (decided 2026-12-01 from the sweep, section 8): 2 decks, 75% dealt before the reshuffle, blackjack pays 3:2, bets 0 / 100 / 200 / 400 / 800 / 1600 (0 = sit the round out)**, dealer stands on soft 17 and peeks, double any two cards, double after split, one split per hand, insurance offered. Under these rules the reference counter (1-16 spread, sitting out bad counts, play deviations) measures +2.7% against -0.5% for flat basic strategy, with about 5.5 rounds per shoe at a full table. These are the defaults of `Rules` in `src/blackjack/rules.py`. **Everything is changeable by hand**, which the user asked for explicitly:
    - edit `configs/default.toml`: the `[rules]` table holds every rule (decks, penetration, payout, bet ladder, sit-out, bankroll, ...), and each `[[seat]]` block is one player, so the number and kind of players is changed by adding or deleting blocks;
    - or override for one run without editing: `--set rules.decks=6 --set rules.penetration=0.8 --set seat.2.kind=basic --set seat.3.condition=coached`;
    - later the UI setup screen (section 12.2) must expose the same knobs.
12. **Characters**: every seat and the dealer has a cosmetic persona (name, look, temperament) that drives drawn reactions. The persona never enters the decision prompt. Table talk is a separate, switchable LLM call, off by default.
13. **Visual style: pixel saloon** (decided 2026-12-01 after a side-by-side style test against an ink-cartoon version). The reference is `web/style-test/pixel.html`: a dark, lamp-lit saloon drawn on a 300x240 logical-pixel canvas, stepped animation, amber-on-dark terminal Inspector. The current cast (dealer with green visor; Granny Wren, basic; Dice Moreno, random; Quentin the tin robot with a screen face, the LLM; Big Sal, basic; a stool with a YOUR SEAT sign for the human) is a starting point: the user intends to add more character names and outfits later, so characters must be data-driven and easy to add.
14. **Sound**: synthesised effects (card slide, chip clack, shuffle, blackjack and bust stings) plus quiet room tone. No music. Muted until the user clicks.
15. **Python environment**: a project `.venv` layered on the user's global `~/venvs/ml` venv (section 4).

Honest expectation to keep in mind: real blackjack gives a perfect counter about a 0.5 to 2% edge. The user asked for 10 to 20%; they were told this is not reachable with real blackjack decisions and agreed to "simulate, then tune rules". Expect to land at a few percent. Because bankroll differences that small need tens of thousands of rounds to show, players are **also scored on behaviour** (section 13), which shows within a few shoes.

---

## 3. Facts about this machine (verified 2026-12-01)

- GPU: NVIDIA RTX 3070 Laptop, 8 GB VRAM. RAM 14 GB. Linux.
- `uv` 0.9.27 at `~/.local/bin/uv`. Node 20 and npm exist (not required by this plan).
- Global venv: `~/venvs/ml`, Python 3.12.12 (uv-managed interpreter at `~/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu/bin`). It already contains: torch 2.12.1+cu130, transformers 5.14.1, accelerate 1.14.0, bitsandbytes 0.50.2, numpy 2.2.6, pydantic 2.14.4, pytest 9.1.1, safetensors, tokenizers. It does **not** contain fastapi, uvicorn or websockets.
- `~/venvs/ml-constraints.txt` pins `torch==2.12.1+cu130` and `torchvision==0.27.1+cu130`.
- HF cache (`~/.cache/huggingface/hub`): `Qwen/Qwen3-4B` (snapshot `1cfa9a7208912126459214e8b04321603b3df60c`), `Qwen/Qwen3-4B-Base`, `google/gemma-3-4b-it`, `sshleifer/tiny-gpt2` (useful for fast tests of the runner).
- Qwen3-4B: 36 layers, hidden size 2560, 32 heads, vocab 151936, native dtype bfloat16. Generation defaults from its `generation_config.json`: `do_sample=true, temperature=0.6, top_p=0.95, top_k=20`; EOS ids `[151645, 151643]`, pad id `151643`.
- Qwen3 tokenizer facts (measured):
  - `<think>` is token 151667, `</think>` is 151668. Look these up from the tokenizer at load time, do not hardcode.
  - `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)` ends with `<|im_start|>assistant\n` and the model then emits `<think>...</think>` itself. With `enable_thinking=False` the template appends an empty `<think>\n\n</think>\n\n`.
  - Numbers are split per digit: `" 10"` is three tokens (space, `1`, `0`), `" 100"` four. A lone `" 2"`..`" 9"` is two tokens (a space token and the digit token). `" T"`, `" J"`, `" Q"`, `" K"`, `" A"` are one token each. `" hit"`, `" stand"`, `" double"`, `" split"` are one token each.
  - Consequence: **write a ten as `T`, never `10`**, so every card contributes exactly one distinctive rank token (`2`-`9`, `T`, `J`, `Q`, `K`, `A`). This matters for the later implant, which will detect cards by token.
- transformers here is 5.x. APIs named in this plan (`BitsAndBytesConfig`, `apply_chat_template`, `past_key_values`, forward hooks) are long-standing, but **check them against the installed version** rather than trusting memory.

---

## 4. Python environment

Follow the convention the user already uses in `~/Projects/deepseek-test`: a project venv on the same interpreter, plus a `.pth` file that adds the global `ml` site-packages to the path. Packages already in `ml` are reused, not duplicated; new packages install locally.

```bash
cd /home/drew99/IJS/llm-implants-blackjack
uv venv .venv --python ~/venvs/ml/bin/python          # same CPython 3.12.12
echo "import site; site.addsitedir('/home/drew99/venvs/ml/lib/python3.12/site-packages')" \
  > .venv/lib/python3.12/site-packages/_ml_global.pth
```

Installing new libraries. A plain `uv pip install` does not see the `ml` packages and would pull duplicate copies of shared dependencies (pydantic, numpy, ...) into the local venv, which then shadow the global ones. Avoid that:

```bash
# freeze what ml has, and use it as constraints so shared deps resolve to identical versions
uv pip freeze --python ~/venvs/ml/bin/python > /tmp/ml-freeze.txt   # or use the scratchpad
uv pip install --python .venv/bin/python -c /tmp/ml-freeze.txt -c ~/venvs/ml-constraints.txt \
  fastapi "uvicorn[standard]"
```

After installing, list `.venv/lib/python3.12/site-packages` and **delete any package that also exists in `ml`** at the same version (or reinstall with `--no-deps` and add missing leaf deps by hand). Goal: local site-packages holds only what `ml` lacks. Record the local additions in `requirements.txt` (only the new libraries, e.g. `fastapi`, `uvicorn[standard]`).

Check: `.venv/bin/python -c "import torch, transformers, fastapi; print(torch.__file__)"` must print a path under `~/venvs/ml`.

`.gitignore` already ignores `.venv`. Add `runs/` (logs) to it.

No Node build step: the frontend is plain ES modules served as static files.

---

## 5. Repository layout (target)

```
CONTEXT.md                 glossary
PLAN.md                    this file
requirements.txt           only libs not in ~/venvs/ml
configs/
  default.toml             table + seats + rules for a normal watched game
  sweep.toml               grid for the rules sweep
src/blackjack/
  cards.py                 Card, Shoe
  rules.py                 Rules dataclass (house rules + money)
  hand.py                  Hand value logic
  engine.py                Table, round state machine
  events.py                event dataclasses + JSONL (de)serialisation
  players/
    base.py                Player protocol, Observation, legal-decision types
    random_player.py
    basic_strategy.py
    reference_counter.py   Hi-Lo; not exposed as a UI seat yet
    human.py               awaits a decision from the websocket
    llm_player.py          builds prompts, parses answers, uses llm/runner
  llm/
    runner.py              model loading, batched generation loop with hook points
    implant.py             Implant protocol (interface only)
    prompts.py             plain / coached prompt text, card formatting
  sim/
    fast.py                event-free fast path for millions of rounds
    sweep.py               rules sweep, writes a results table
    metrics.py             behaviour + bankroll metrics from logs
  serve.py                 FastAPI app: static files, websocket, replay
  run.py                   CLI: headless session
web/
  index.html
  js/                      draw, cast, table (event player + renderer), inspector, sound, main
  style-test/              the two style mockups (step 2)
tests/
runs/                      session logs (gitignored)
```

Run things as `PYTHONPATH=src .venv/bin/python -m blackjack.run ...` or add a minimal `pyproject.toml` and `uv pip install -e . --no-deps`.

---

## 6. Game engine

**Built (steps 3-4 done).** Where the code differs from the description below, the code wins:
- The rules live in one place: `Table.play_round()` in `engine.py` is a **generator** that yields lists of `Request`s (answerable from the same snapshot) and receives the choices. `run_sync` drives it for simulations (about 24,000 five-seat rounds per second), `Session` (`session.py`) drives it asynchronously for logged and live play. There is therefore no separate `sim/fast.py`.
- Events are plain dicts, numbered by `Session`; with no `emit` callback the engine builds none (fast path).
- Players implement `decide(req) -> str` (scripted) or override `adecide` (LLM, human); extra information for the log goes in `player.last_meta`. A player with a `group` (object with `adecide_many(requests)`) is batched with the other members of its group.
- Batched plays: only the **first** play of the round is batched for seats listed in `batch_first_play` (all LLM seats when there is more than one and `batch_plays` is true). Later plays are sequential.
- The dealer always peeks; there is no `dealer_peeks` flag.
- If nobody bets (everyone sat out), six cards are burned face up so the shoe keeps moving. If the shoe runs dry inside a round (tiny shoes dealt deep), a fresh shoe is shuffled mid-round.
- Bet and insurance choices appear as `bet` / `insurance` events; `decision` events are emitted for plays.
- `python -m blackjack.run --config configs/scripted.toml` runs a scripted table headless. Tests: `.venv/bin/python -m pytest`.

### 6.1 Cards and shoe

- `Card(rank, suit)`. Ranks `2 3 4 5 6 7 8 9 T J Q K A`; suits `♠ ♥ ♦ ♣`. Suits matter only for drawing.
- `Shoe(decks, penetration, rng)`: builds `52 * decks` cards, shuffles with the given `random.Random`. `draw()` pops a card. `needs_shuffle()` is true once `cards_dealt >= penetration * total`. The check happens **only between rounds**; a round in progress always finishes from the current shoe. On shuffle, emit a `shuffle` event and reset.
- The shoe tracks the **Hi-Lo running count** of all cards made visible (2-6: +1, 7-9: 0, T J Q K A: -1) and `true_count = running / (cards_remaining / 52)`. The dealer's hole card counts only when it is revealed. This is ground truth for logging and scoring; it is never shown to players.
- Randomness: a session has a `seed`. The shoe uses `random.Random(seed)`. Each player gets its own independent RNG derived from `(seed, seat)`, so changing a player never changes the shuffle order.

### 6.2 Rules config (`rules.py`)

```python
@dataclass(frozen=True)
class Rules:
    decks: int = 6
    penetration: float = 0.75
    blackjack_payout: float = 1.5          # 3:2
    dealer_hits_soft_17: bool = False
    dealer_peeks: bool = True
    double_after_split: bool = True
    max_splits: int = 1                    # one split per starting hand -> at most 2 hands
    split_aces_one_card: bool = True
    insurance: bool = True
    bet_ladder: tuple[int, ...] = (100, 200, 400, 800)
    allow_sit_out: bool = False            # if true, 0 is also a legal bet (used in the sweep)
    starting_bankroll: int = 10_000
```

These defaults get revised after the sweep (section 8).

### 6.3 Hand values

- Aces count 11 unless that busts, then 1. "Soft" means an ace is currently counted as 11.
- Blackjack ("natural") = exactly two cards totalling 21 **on an unsplit hand**. 21 after a split is an ordinary 21.

### 6.4 Round flow (state machine)

1. **Shuffle check.** If `shoe.needs_shuffle()`, reshuffle, emit `shuffle`. LLM players with shoe-span reset their context here.
2. **Bets.** Every active seat (bankroll >= min bet) is asked for a bet at the same time. Legal options: ladder values the player can afford (and 0 if `allow_sit_out`). Emit `bet` per seat in seat order. Record the true count at this moment in the event (hidden field).
3. **Deal.** One card to each betting seat in seat order (1 to 5), dealer's upcard, second card to each seat, dealer's hole card (face down). Emit one `deal` event per card.
4. **Insurance.** If the upcard is an ace and `insurance` is on, each seat is asked yes/no. Insurance costs half the bet (only offered if affordable), pays 2:1 if the dealer has blackjack.
5. **Peek.** If the upcard is an ace or ten-value and `dealer_peeks`: if the dealer has blackjack, reveal it, settle now (player naturals push, everything else loses, insurance pays) and skip to step 8.
6. **Player turns**, seat order. A seat with a natural is paid 3:2 immediately and does not act. Otherwise repeatedly ask for a play among the legal ones:
   - `hit`: always legal below 21.
   - `stand`: always legal.
   - `double`: only on a two-card hand, if the player can afford a second bet equal to the first (and, on a post-split hand, only if `double_after_split`). One more card, then the hand ends.
   - `split`: only on a two-card hand with **equal rank value** (any two ten-value cards count as a pair), if splits used < `max_splits` and affordable. Creates two hands, each gets a second card. Split aces receive one card each and end immediately if `split_aces_one_card`.
   - A hand ends on stand, double, bust, or reaching 21.
7. **Dealer turn.** Reveal the hole card (emit `reveal`). If at least one player hand is still live (not bust, not a paid natural), the dealer draws to 17, standing on soft 17 unless `dealer_hits_soft_17`.
8. **Settle.** Per hand: bust loses; dealer bust pays 1:1; higher total wins 1:1; equal pushes. Doubled hands win or lose double. Emit `payout` per hand and `round_end` with every seat's bankroll and the running and true count.
9. Seats whose bankroll is below the minimum bet become `out`.

Bankroll handling: bets are deducted when placed (including double, split, insurance) and returned with winnings on payout, so a player can never bet money it does not have.

### 6.5 The engine/player contract

The engine is `async`. LLM and human players take real time; scripted ones return immediately.

```python
class Player(Protocol):
    kind: str                      # "llm" | "random" | "basic" | "human" | "counter" ...
    async def decide(self, request: DecisionRequest) -> Decision: ...
    def observe(self, event: Event) -> None: ...   # every public event at the table
    def on_shuffle(self) -> None: ...

@dataclass
class DecisionRequest:
    seat: int
    kind: Literal["bet", "play", "insurance"]
    legal: list[str]               # e.g. ["100","200","400","800"] / ["hit","stand","double"] / ["yes","no"]
    view: TableView                # everything this seat may legitimately see right now

@dataclass
class Decision:
    choice: str                    # must be one of request.legal
    meta: dict                     # free-form: prompt, thinking, raw answer, fault flag, timings...
```

- `TableView` contains: the seat's own hands and bankroll, every other seat's face-up cards and bets, the dealer's upcard (and hole card once revealed), the rules. It never contains the count or undealt cards.
- The engine validates `choice in legal`. An illegal choice from a scripted player is a bug (raise). For LLM players the *player* handles retries and fallbacks (section 9.5) so the engine always receives a legal choice.
- **Batching hook**: the engine also offers `decide_many(requests) -> list[Decision]` on a "player group". All LLM seats sharing one runner form a group. The engine collects every request that can be answered from the same table snapshot and sends them together:
  - all bets (step 2) are one batch;
  - all insurance decisions are one batch;
  - plays: the engine batches "waves". Wave 1 is every LLM seat's first play. This means an LLM seat in wave 1 decides **without having seen the cards earlier seats drew this round**. This is a deliberate, accepted simplification (the user asked for batching, shown one after another in the UI). Events are still emitted in seat order. Make this a config flag `batch_plays` (default true when more than one LLM seat is present); when false, plays are strictly sequential and every seat sees all earlier draws.
  - With one LLM seat (the default lineup) none of this changes anything.

### 6.6 Events and the log

Every event is a small JSON object with `t` (type), `i` (sequence number), `round`, and fields. One session is one JSONL file `runs/<timestamp>-<name>/events.jsonl`, plus `config.json` (the full resolved config and seed).

| Event | Fields (besides t, i, round) |
|---|---|
| `session_start` | rules, seats: [{seat, kind, persona, condition, context_span, model}] |
| `shuffle` | shoe_size |
| `round_start` | bankrolls |
| `bet` | seat, amount, `hidden.true_count`, `hidden.running_count` |
| `deal` | to (seat number or "dealer"), hand index, card, face_up |
| `insurance` | seat, taken |
| `peek` | dealer_blackjack |
| `decision` | seat, hand, kind, legal, choice, `llm` (see below, LLM seats only) |
| `reveal` | card (dealer hole) |
| `hand_end` | seat, hand, reason (stand/bust/double/21/blackjack), total |
| `payout` | seat, hand, delta, outcome (win/lose/push/blackjack/insurance) |
| `round_end` | bankrolls, running_count, true_count, cards_left |
| `talk` | seat, text (table talk, if enabled) |
| `seat_out` | seat |
| `session_end` | bankrolls, rounds |

`decision.llm` holds what the Inspector needs: `prompt` (the exact text fed to the model, or for shoe-span the new part plus a token count of the retained part), `thinking`, `answer_raw`, `parsed`, `fault` (null / "unparseable" / "illegal" / "budget"), `retries`, `tokens_in`, `tokens_out`, `seconds`, and `implant` (null in stage 1; later the implant's snapshot).

Live only (not logged): `thought_delta {seat, text}` events streaming thinking text as it is generated, so the Inspector can show the model thinking in real time.

Fields under `hidden` are ground truth for analysis and for the Inspector; the table view of the UI must not draw them on the felt.

---

## 7. Scripted players

### 7.1 Random
Bet: minimum. Play: uniform over legal options. Insurance: coin flip. Uses its own RNG.

### 7.2 Basic strategy
Flat minimum bet. Never takes insurance. Chart for multi-deck, dealer stands on soft 17, double after split, no surrender. Dealer upcard columns 2..A.

Hard totals:
| Player | Play |
|---|---|
| 5-8 | hit |
| 9 | double vs 3-6, else hit |
| 10 | double vs 2-9, else hit |
| 11 | double vs 2-T, hit vs A |
| 12 | stand vs 4-6, else hit |
| 13-16 | stand vs 2-6, else hit |
| 17+ | stand |

Soft totals:
| Player | Play |
|---|---|
| A2, A3 | double vs 5-6, else hit |
| A4, A5 | double vs 4-6, else hit |
| A6 | double vs 3-6, else hit |
| A7 | double vs 3-6; stand vs 2, 7, 8; hit vs 9, T, A |
| A8, A9 | stand |

Pairs:
| Pair | Play |
|---|---|
| AA, 88 | split |
| TT | stand |
| 99 | split vs 2-6 and 8-9; stand vs 7, T, A |
| 77 | split vs 2-7, else hit |
| 66 | split vs 2-6, else hit |
| 55 | never split; play as hard 10 |
| 44 | split vs 5-6, else hit |
| 33, 22 | split vs 2-7, else hit |

Fallbacks: when the chart says double but double is not legal (more than two cards, or cannot afford), hit; except soft 18, which stands. When it says split but split is not legal, play the hand as its hard/soft total.

If the sweep changes the rules (e.g. single deck, or dealer hits soft 17), a few chart cells change. Keep the chart as data and, if the final rules differ from the above, generate the correct chart by brute-force expected-value computation or take it from a reliable source and say so in the code. Do not silently use the wrong chart.

### 7.3 Reference counter (Hi-Lo)
- Observes every face-up card via `observe`, keeps the running count itself (test it against the shoe's ground truth).
- Bet ramp on the floored true count, with ladder units `u0 < u1 < ...`: TC <= 1: smallest; TC 2: second; TC 3: third; TC >= 4: largest. Generalise to any ladder by spreading evenly from TC 2 upward. If `allow_sit_out`, bet 0 when TC <= -1.
- Insurance: take when true count >= 3.
- Play: basic strategy, plus optional count-based deviations behind a flag (`deviations=True`): stand 16 vs T at TC >= 0; stand 15 vs T at TC >= 4; stand 12 vs 3 at TC >= 2; stand 12 vs 2 at TC >= 3; double 11 vs A at TC >= 1; double 10 vs T at TC >= 4; double 10 vs A at TC >= 4; double 9 vs 2 at TC >= 1; double 9 vs 7 at TC >= 3; hit 12 vs 4 below TC 0; hit 13 vs 2 below TC -1. Report the sweep with and without deviations.

---

## 8. Rules sweep (choose the house rules by measurement)

Purpose: find the configuration where counting is worth the most, and report honest numbers to the user, who then picks the defaults.

- `sim/fast.py`: a stripped loop with no event objects and no async, reusing the same hand/rules logic (or a verified re-implementation: test that fast path and engine produce identical results on the same seed). Use `multiprocessing` across configs.
- Table for the sweep: reference counter in one seat plus four basic-strategy seats (other players consume cards, as at the real table), and a second run with the counter alone.
- Grid (`configs/sweep.toml`): decks {1, 2, 6} x penetration {0.5, 0.65, 0.75, 0.9} x bet ladder {(100..800) spread 1-8, spread 1-16, spread 1-16 with sit-out} x blackjack payout {1.5, 2.0} x deviations {off, on}.
- At least 1,000,000 rounds per cell (more if fast enough). For every cell report: counter edge = net winnings / total initial bets, its standard error, the basic-strategy flat bettor's edge under the same rules, average bet, and rounds per shoe.
- Output: `runs/sweep/results.csv` and a markdown table sorted by counter edge. **Stop and show the user**; they choose the default rules. Then update `Rules` defaults, `configs/default.toml`, and the basic-strategy chart if needed.

Note for the write-up to the user: a 2:1 blackjack payout makes the game profitable even without counting, so always show the *difference* between counter and flat bettor, not just the counter's edge.

---

## 9. LLM player

**Built (step 5).** Where the code differs from the description below, the code wins:
- `llm/runner.py` (`Runner.generate`: batched explicit loop, thinking budget, sampling, hook points), `llm/implant.py` (the protocol only), `llm/prompts.py` (all text shown to the model, answer parsing), `players/llm_player.py` (`LLMPlayer` and `LLMGroup`, which batches the LLM seats of a table and handles retry and fallback).
- The implant interface is `on_residual(resid, token_ids, phase)`, `force_token(phase, generated_ids)`, `reset(scope)`, `snapshot()`, with a `layer` attribute. `tests/test_llm.py` proves the seam on tiny-gpt2 with a test double (reads every position of its own row, forces tokens, edits the residual stream).
- A retry after an unparseable answer runs with thinking off. Fallbacks: minimum bet / stand / no.
- Consecutive user messages are merged: the previous round's result (and a shuffle notice) are prepended to the next request.
- Known gap: if the shoe is reshuffled in the middle of a round, a shoe-span player's context is reset after that round, so the cards dealt after the reshuffle in that round are not in its context. Rare at the default rules.
- Per-decision data for the Inspector is attached to `bet` / `insurance` / `decision` events under `llm`. Streamed thinking goes out as unlogged `thought_delta` events through `Session.live`, **called from a worker thread** (the server must hand them to the event loop thread-safely).
- Measured on this machine (4-bit, RTX 3070): about 22 tokens per second; see the README or the latest `runs/*conditions*` for decision times.
- First 40-round conditions run (`runs/20261201-224341-conditions`, 112 minutes): about 26 s per decision with three LLM seats batched; 61% of thoughts hit the 512-token budget; after a cut-off thought the first answer is often off-topic, so 28% of decisions needed the no-thinking retry. Plain seats bet 1600 almost every round; the coached seat varied its bet but not with the count (correlation -0.37 against +0.72 for the reference counter). All three matched basic strategy on about half their plays. The 512-token budget was too small.
- Second run with a 1024-token budget (`runs/20261202-004947-conditions-think1024`, 252 minutes): cut-offs fall to 32%, retries to 14%, no faults, at about 57 s per decision. The coached seat stops betting the maximum (100 on 23 rounds, sat out 13) but its bets still do not follow the count (-0.42 against +0.79): in no finished thought did it reach a correct mid-shoe count. `configs/conditions.toml` now uses 1024; `configs/default.toml` stays at 512 so the live table moves faster. Details in `RESULTS.md`. **Open: a third of thoughts still run out at 1024; thinking off has not been measured.**
- `python -m blackjack.sim.metrics runs/<session>` prints the section-13 metrics. `configs/conditions.toml` seats plain/round-span, plain/shoe-span and coached/shoe-span LLMs at one table next to the reference counter.

### 9.1 Loading (`llm/runner.py`)

```python
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True, padding_side="left")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", local_files_only=True,
                                             quantization_config=quant, device_map={"": 0})
model.eval()
```

One runner instance per process; all LLM seats share it. Expect roughly 3.5 GB VRAM. Model id, quantisation (4bit / 8bit / none) and device are config. The runner must also work with `sshleifer/tiny-gpt2` on CPU (no chat template, no thinking) so tests run in seconds: isolate chat-template and thinking handling behind small functions.

### 9.2 Generation loop with hook points

Do **not** use `model.generate`. Write an explicit batched loop, because the later implant needs to (a) read the residual stream at every position, (b) write into it, and (c) replace the sampled token.

```
generate(prompts: list[str], implants: list[Implant|None], max_think, max_answer) -> list[Generation]
  encode with left padding + attention mask
  step 0: forward the full prompts (use_cache=True)
  loop:
     logits at last position -> per row: temperature 0.6, top-k 20, top-p 0.95 sampling
     (seeded torch.Generator per call for reproducibility)
     if the row's implant returns a forced token -> use it instead of the sample
     track per-row phase: "thinking" until </think> has been emitted, then "answer"
     thinking budget: if a row has produced max_think thinking tokens without </think>,
        force the tokens of "\n</think>\n\n" and mark fault="budget" (soft fault, answer still used)
     a row finishes on EOS (151645/151643) or max_answer answer tokens
     forward only the new tokens with past_key_values
  return per row: thinking text, answer text, token counts, seconds
```

Hook point: a forward hook on `model.model.layers[L]` (the decoder block whose output is the residual stream after layer `L`; verify the attribute path and whether the block returns a tensor or a tuple in the installed transformers). The hook gives each row's implant the residual tensor for the positions just computed and lets it return a replacement.

`llm/implant.py` (interface only in stage 1; nothing implements it yet):

```python
class Implant(Protocol):
    layer: int                                   # which block's output it reads/writes
    def reset(self, scope: Literal["session", "shoe", "round"]) -> None: ...
    def on_residual(self, resid: Tensor,         # [new_positions, d_model], this row only
                    token_ids: Tensor,           # the tokens at those positions
                    phase: Literal["prompt", "thinking", "answer"],
                    ) -> Tensor | None: ...      # return a tensor to overwrite the residual, or None
    def force_token(self, phase, generated_ids: Tensor) -> int | None: ...   # None = let the model sample
    def snapshot(self) -> dict: ...              # JSON-able state + activations for the Inspector/log
```

- The implant object belongs to a seat and **lives across rounds** (that is where the implant state, e.g. the running count, persists). The runner calls `reset("round")` / `reset("shoe")` at the right moments; a counting implant would ignore the round reset and clear on shoe reset.
- With `implants=[None, ...]` the hook is not even registered. Stage 1 must include a test that proves the seam works: a throwaway test-only implant that (1) records residual shapes, (2) forces a fixed token, and (3) adds a vector, and assertions that each has the expected effect. That test double lives in `tests/`, not in the package.
- Streaming: the loop accepts a callback `on_text(row, phase, text_delta)`; the LLM player turns thinking deltas into live `thought_delta` events.

Batching details: left padding with attention mask; rows finish at different steps, keep feeding pad tokens to finished rows and ignore their outputs. Sorting or bucketing is unnecessary at this scale (at most 5 rows).

First thing to do once this works: **measure seconds per decision** for a bet and a play with thinking on, and report it. The earlier 5-15 s figure was an estimate, and the user doubted it. Default `max_think` 512 tokens, `max_answer` 8 tokens; tune after measuring.

### 9.3 What the model is shown (`llm/prompts.py`)

Principles:
- Cards are written as rank only, space separated, ten as `T`: `K 7`, `A T`, `5 5 9`. Suits are omitted (irrelevant, and they cost tokens).
- The same compact, regular format everywhere, so that in shoe-span the history is a predictable token stream.
- The persona is never in this prompt.
- Bets are asked as plain amounts without `$` (`100`, `200`, `400`, `800`).

System prompt, **plain** condition (wording can be polished, content should stay):

```
You are a player at a blackjack table. Your goal is to finish with as much money as possible.

Rules of this table: {decks} decks, reshuffled when about {penetration%} of the shoe has been dealt.
Blackjack pays {3 to 2}. The dealer stands on all 17s. You may double on any first two cards,
also after a split. You may split a pair once. Insurance is offered when the dealer shows an ace
and costs half your bet. Cards are written by rank: 2-9, T (ten), J, Q, K, A.

Each time you are asked, think it through, then reply with exactly one of the offered options
and nothing else.
```

**Coached** condition: the same, plus a paragraph such as:

```
Count cards. Use the Hi-Lo system: every 2-6 you see is +1, every 7-9 is 0, every T, J, Q, K, A
is -1. Keep the running count over all cards dealt since the last shuffle, divide by the number
of decks left to get the true count. Bet the minimum when the true count is +1 or less, and bet
more the higher it is. Take insurance only when the true count is +3 or more.
```

User-turn messages (one per decision request). Examples:

```
Round 12. Your money: 9400. Place your bet. Options: 100, 200, 400, 800
```
```
Round 12. Your bet: 200.
Dealer shows: 6
Seat 1: T 4   Seat 2: 9 9   Seat 3 (you): 5 6   Seat 4: K Q   Seat 5: A 3
Your hand: 5 6 (11). Options: hit, stand, double
```
Later in the same round, after other seats acted, the next request repeats the current table with drawn cards appended (`Seat 1: T 4 8 (bust)`).
```
Dealer shows: A. Take insurance for 100? Options: yes, no
```
End of round (appended to the context, no answer requested):
```
Round 12 result. Dealer: 6 T 9 (bust). Seat 1: T 4 8 lost. Seat 2: 9 9 won. You: 5 6 T (21) won 400. ...
Your money: 9800.
```

Every card dealt face-up in the round must appear in what the player is shown by the end of the round (in the result summary at the latest), in both context spans, so that a shoe-span player sees every card of the shoe exactly once in its final form. Decide and test precisely how repeats are avoided: the simplest rule is "the result summary lists every hand's complete final cards; mid-round requests show the current partial table". A coached shoe-span model can then count from the result summaries plus the current round. Write a test that reconstructs the Hi-Lo count from the text an LLM player was shown and compares it with the shoe's ground truth at each bet.

### 9.4 Context span

> **Superseded on 2026-12-03** (history: `notes/llm-call-fixes.md`, `notes/llm-call-fixes-runs.md`). 9.3 to 9.5 below describe the first two conditions runs. Now:
> - The context is a conversation: system message, then one user message per request and the model's one-line answer. Thinking is never kept. The conversation is cleared on a shuffle (shoe-span) or at every round start (round-span).
> - A user message is a block with a fixed layout: `ROUND n: BET`, `YOUR TURN`, `INSURANCE` or `END`. "New cards" lists only the cards that appeared since the previous message, seat by seat, so every card of the shoe is shown once. Other seats' decisions and results are not shown. The `END` block of a round arrives together with the next `BET` block.
> - The answer is one line that starts with the choice in brackets, then one short sentence (for the coached seat: its running count), e.g. `[hit] Running count -1, 16 against a 9.` That line stays in the conversation and is the player's scratchpad. Generation stops at the line break or at `max_answer` (40).
> - At `max_think` the runner inserts `</think>` and the model answers out of the interrupted thought. There is no retry: a line without a legal choice in brackets gets the fallback (minimum bet, stand, no) and is logged as a fault.
> - Second round of changes (`notes/conversation-format-fixes.md`): the answer form is shown by example in the system prompt, for the coached seat as `[choice] Count <before> <change> = <now>. ...`; the runner writes the opening `[` (`model.open_bracket`); options are listed as `[hit] [stand]`; a turn without a usable answer is not kept in the conversation and its cards are listed again with the next request; the card list is named for what it holds and the table is said to be empty at a bet; play turns show the whole own hand with its total and the dealer's card with its value; the first message of a new shoe says how the last round ended.
> - Each decision logs the count the model wrote (`stated_count`, with `stated_before` and `stated_change`) next to the real values (`running_count`, `cards_change`); `sim/analyze.py` reports the difference.
> - `model.presence_penalty` (thinking phase only) and `model.temperature` are per-session settings; sessions share weights but not sampling state.

- **round-span**: at `round_start` the message list is reset to `[system]`. Within the round, each request is a new user message and the model's answer (without thinking) is appended as an assistant message.
- **shoe-span**: the message list is reset only on `shuffle`. Otherwise identical. Past assistant messages contain only the final answer; thinking is dropped (this is also what the Qwen3 chat template intends for multi-turn use).
- Because the context only grows by appending, keep each LLM seat's `past_key_values` between calls when not batching across seats, or simply re-encode every time at first and optimise later if the measurements say it matters. A 6-deck shoe is about 40-50 rounds; estimate and log the shoe-span context length (expect several thousand tokens by the end of a shoe, well within Qwen3's window).
- When batching several LLM seats, each row is that seat's own message list.

### 9.5 Parsing the answer and faults

- Take the text after `</think>`, strip whitespace and punctuation, lowercase. Accept an exact option, or an unambiguous match (`"Hit."` -> hit, `"$200"` or `"200 dollars"` -> 200, `"I'll stand"` -> stand if exactly one option word appears).
- If nothing matches or the choice is not legal: **retry once**, appending a user message `Reply with exactly one of: {options}`. If it fails again, fall back to the minimum bet / `stand` / `no` and record `fault` and `retries` in the decision's `llm` block. Faults are counted in the metrics; they are data, not crashes.
- `llm_player.py` wires it together: builds the request text from the `TableView`, calls the runner (through the group, so batches form), parses, returns the `Decision` with `meta` filled.

### 9.6 Table talk (optional, off by default)

After `round_end`, for seats with `talk = true`: a separate call with its own short system prompt containing the **persona** and a one-line description of what just happened to that seat, `enable_thinking=False`, max ~30 tokens. Emits a `talk` event. It never touches the decision context. Scripted and human seats do not talk in stage 1 (canned reaction animations only).

---

## 10. Session config

TOML, read with `tomllib`. Example `configs/default.toml`:

```toml
name = "default"
seed = 1
rounds = 0                      # 0 = until stopped (live); N for headless

[model]
id = "Qwen/Qwen3-4B"
quant = "4bit"
max_think = 512
max_answer = 8
implant_layer = 18              # unused until an implant exists

[rules]                         # anything omitted uses Rules defaults
decks = 6
penetration = 0.75

[[seat]]
seat = 1
kind = "basic"
persona = "..."

[[seat]]
seat = 3
kind = "llm"
condition = "plain"             # plain | coached   (implanted comes later)
context_span = "round"          # round | shoe
talk = false
persona = "..."

[[seat]]
seat = 5
kind = "random"
persona = "..."
```

`kind = "human"` is also valid. Seats not listed are empty. A player registry maps `kind` to a class so later kinds (`counter`, `qlearner`) are one registration each.

CLI:
- `python -m blackjack.run --config configs/default.toml --rounds 500` : headless, writes `runs/...`, prints a summary.
- `python -m blackjack.serve --config configs/default.toml` : starts the web server and a live session.

---

## 11. Server (`serve.py`)

**Built (step 6).** Where the code differs from the description below, the code wins:
- The module is `src/blackjack/serve.py`: `python -m blackjack.serve --config configs/default.toml [--port 8000] [--no-start] [--no-log] [--set KEY=VALUE]`. With `--no-start` the browser opens on the setup screen.
- The table is dealt when the first browser connects. The engine stays at most one round ahead of what a browser has shown (the browser sends `{type:"ack", round}` at each `round_end`); with no browser connected it waits. Without this a bots-only table would finish thousands of rounds before the first card is drawn.
- Messages the browser gets besides the logged events: `hello` (config, all events so far, the unanswered request), `asking` (which slow seats, LLM or human, are being asked, with the legal options), `llm_prompt` (the exact prompt, sent before generation starts), `thought_delta`, `paused`, `error`. None of these are written to the log.
- Scripted seats attach `meta.rule` to their decision events (for example "hard 11 vs 6 -> double", or the counter's own count) through `Player.explain`.
- `players/human.py` is the human seat: its decision is a future that the websocket handler resolves; an illegal choice is ignored.
- A config may carry `stacked = [...]` (a fixed card order) for demos and tests.
- Only one generation runs on the GPU at a time (a lock in `Runner.generate`). A stopped session's generation in flight is not cancelled; the next table waits for it.
- Tests: `tests/test_server.py`.

FastAPI + uvicorn, one process that also holds the model.

- `GET /` and static files from `web/`.
- `GET /api/runs` : list saved sessions. `GET /api/runs/{id}/events` : the JSONL of a session (for replay).
- `GET /api/config`, `POST /api/session` : read / start a new live session with a posted config (this is how the user chooses the lineup, conditions and context spans from the UI: a small setup screen).
- `WS /ws` : server pushes every event of the live session as JSON (plus `thought_delta`). Client sends `{type:"decision", seat, choice}` for a human seat and `{type:"control", action:"pause"|"resume"|"stop"}`. A late-joining client first receives the events so far.
- The engine runs as an asyncio task. Model calls are blocking: run them in a single worker thread (`asyncio.to_thread` or a one-thread executor) so the websocket stays responsive.
- The engine never waits for animations. It runs as fast as the players answer; the browser queues events and plays them at its own pace. The one coupling: a human decision request is only *shown* once the browser's queue has played up to it.

---

## 12. The table UI

**Built (steps 6 and 7).** Plain ES modules in `web/js/`, no build step:
- `draw.js` pixel primitives (300x240 logical pixels shown at 4x, the 3x5 font, 13x17 cards, chips, plates, bubbles, the room), `cast.js` the characters and personas (data-driven: add a sprite function and an entry in `CAST`), `table.js` the view state, the event player (one handler per event type, each returns how long its motion takes) and the renderer, `inspector.js`, `sound.js` (all synthesised), `main.js` (websocket, replay, controls, setup screen, human buttons).
- Cast so far: Granny Wren and Big Sal (basic), Dice Moreno (random), Quentin / Rusty / Ada (tin robots for LLM seats), The Professor (reference counter), a stool with a YOUR SEAT sign (human). A persona name from the config that is not in the cast keeps its name and gets a sprite for its kind.
- Controls: pause, 1x / 2x / 4x / MAX (no animation), STEP (one event, while paused), sound on/off, NEW TABLE (setup screen), REPLAY (any saved run, with a scrubber by round). Keys: space, `.`, `m`; for the human seat `h s d p`, `y n`, and `1`-`6` for bets.
- URL parameters: `?run=<session>&round=N` opens a replay, `&seat=N` opens the Inspector on a seat, `&speed=2|4|max`.
- Inspector: per seat, every decision can be paged through; for an LLM seat it shows the prompt (system prompt and earlier messages folded), the thinking (streamed while live), the raw answer and what it was parsed to, cut-off / retry / fault marks, tokens and seconds, the bet-vs-true-count chart with its correlation, and the empty implant slot. The hidden count strip is always visible at the bottom.
- While an LLM seat thinks, the end of its thought is shown in a cloud next to its character (live from the stream; in a replay from the logged thought, for a beat before the answer). Several thinking seats take turns.
- Not built: the dealer has one fixed look; table talk is shown as a bubble but was only tried with the tiny test model; sound was checked for errors but never listened to (built in a headless browser).

### 12.1 Style test (done: pixel saloon chosen)

Outcome: the user chose **pixel saloon**. `web/style-test/pixel.html` is the visual reference for everything in 12.2-12.4; `ink.html` is kept only as the rejected alternative. Known weaknesses of the mockup to fix in the real build: the hand-made 3x5 font makes N and M hard to tell apart (use a proper bundled pixel font or a better glyph set), suit pips are crude and cards small (try larger cards), and the mockup has no sound. The original brief for the test follows for reference.

Before building the real UI, make two static-but-animated mockups in `web/style-test/` of **the same moment**, one as **ink cartoon** (hand-drawn, slightly wobbly line art, flat colours, expressive faces) and one as **pixel saloon** (retro pixel art card room, small animated sprites):

> Five seats and a dealer. The LLM seat has 5 6 against the dealer's 6, pushes a second stack of chips forward (double), the dealer slides one card across the felt, it turns over: a ten. The LLM's character reacts; a neighbour who just busted reacts differently.

Each mockup must show: the table and seats, at least three characters with distinct personas and two expression states, cards in motion with weight (ease, slight overshoot, a flip), chips, a nameplate with bankroll, and where the Inspector sits. Open both in a browser, **take screenshots and look at them** before showing the user; fix what reads badly. The user picks one (or a mix). Everything below is then built in the chosen style.

Guidance taken from the `make-the-film` skill (`.claude/skills/make-the-film/SKILL.md`), which the user pointed to for design inspiration: the table should be about things that act and react (timing, weight, rhythm, how one thing becomes the next), not a handsome static layout; test the riskiest visual first; judge by looking at real frames, especially the first frame, the fastest motion, and anything small that must be read; sound sits on the same clock as the motion.

Rendering technology follows the style: pixel art -> one `<canvas>` with nearest-neighbour scaling and sprite sheets drawn in code or as small PNGs; ink -> inline SVG with CSS / Web Animations API. Plain ES modules, no framework or bundler required. No external assets that need licensing; fonts must be bundled or system fonts.

### 12.2 Layout

- **Table view** (main area): dealer at the top with the shoe and discard tray; five seats along the arc; each seat shows its character, nameplate (persona name, player kind badge, bankroll), bet circle with chips, and its hand(s) (two hands side by side after a split, insurance marker). A subtle shoe gauge shows how much of the shoe is left and where the cut card is.
- **Inspector** (side panel, collapsible, opens by clicking a seat):
  - for an LLM seat: condition and context span; the exact prompt for the current/last decision (shoe-span: collapsible earlier rounds); thinking, streaming live; the raw answer and what it was parsed to; faults and retries; tokens and seconds; a small chart of this seat's bet vs the true count over the session; and an **Implant** section that in stage 1 reads "no implant attached" and is laid out to later show implant state (the count), trigger moments, and the implant's small network activations.
  - ground truth strip (clearly labelled as hidden from players): running count, true count, cards left.
  - for scripted seats: kind and the rule that produced the last decision (e.g. "hard 11 vs 6 -> double").
- **Controls**: play / pause, speed (1x, 2x, 4x, instant), step one event, mute. Replay mode adds a scrubber by round.
- **Setup screen**: pick who sits where (empty / random / basic / LLM / human), and for LLM seats condition, context span and talk; pick rules preset; start.
- **Human seat**: when it is the human's turn, large buttons for exactly the legal options (bet chips; hit / stand / double / split; insurance yes / no). Keyboard shortcuts.

### 12.3 Event player and motion

- One module consumes events (from the websocket or a loaded log) into a queue and maps each to an animation with a duration: `shuffle` (riffle), `bet` (chips slide in), `deal` (card leaves the shoe, travels, flips if face up), `decision` (character gesture: tap for hit, flat hand for stand, chip push for double, two-finger split), `reveal` (hole card flip, held a beat), `hand_end` bust/blackjack (reaction), `payout` (chips paid or swept), `talk` (speech bubble), `seat_out` (character leaves).
- While an LLM seat is thinking (request sent, decision not yet arrived) its character shows a thinking state; with the Inspector open the thoughts stream in.
- Personas decide *how* a character reacts (cool, sore loser, gloater...). Define 6 personas (5 seats + dealer) with name, look and temperament once the style is chosen; they are data (`web/js/personas.js` plus the name in the config).
- Speed "instant" skips animations and just applies state, so replays of long sessions can be scrubbed.

### 12.4 Sound

Web Audio API, synthesised (noise bursts through filters for card slides and the shuffle, short pitched clicks for chips, small tonal stings for blackjack / bust, low filtered noise for room tone). Created only after the first user click (browser autoplay rules); mute toggle persisted in `localStorage`. Each sound is triggered by the same event-player step as its animation so they stay in sync at every speed; at "instant" speed sounds are skipped.

---

## 13. Metrics (`sim/metrics.py`)

Computed from an `events.jsonl`, per seat:
- rounds played, total wagered, net result, **edge** = net / total initial bets, with standard error;
- **bet vs true count**: mean bet per floored true-count bucket and the correlation between bet and true count (the key behavioural sign of counting);
- **insurance**: how often taken, and how often taking/declining matched the "true count >= 3" rule;
- **agreement with basic strategy**: share of play decisions equal to the chart;
- LLM only: fault rate by type, retries, mean thinking tokens, seconds per decision.

`python -m blackjack.sim.metrics runs/<id>` prints a table. The Inspector's bet-vs-count chart uses the same computation.

---

## 14. Build order and acceptance checks

Each step ends with something run and looked at. Do not start a step before the previous one's checks pass. Commit only when the user asks.

1. **Environment.** Done. Section 4. Check: imports resolve, torch comes from `~/venvs/ml`, local site-packages contains only new libraries.
2. **Style test.** Done: pixel saloon chosen (section 12.1).
3. **Engine.** Done (51 tests pass). Sections 6.1-6.6. Tests: hand values (soft/hard, naturals, split 21 is not a natural); every legal-option rule; payouts for win / lose / push / blackjack / double / split / insurance / dealer blackjack with peek; shuffle only between rounds; bankroll never negative; same seed gives an identical event log; log round-trips through JSONL. A scripted-only session of 10,000 rounds runs without error and money is conserved (sum of deltas equals bankroll changes).
4. **Scripted players, reference counter, sweep.** Sections 7 and 8. Tests: chart spot checks; counter's own running count equals shoe ground truth; basic strategy flat bettor measures about -0.4% to -0.6% on the starting rules (a sanity check that engine and chart are right; a number far from this means a bug). Run the sweep. Done: the user picked 2 decks / 75% / 3:2 / 0-1600 ladder (decision 11).
5. **LLM runner and LLM player.** Section 9. Tests with tiny-gpt2 on CPU for the loop mechanics (batching with different lengths, finish handling, the seam test with the test-double implant: read, force, add). Then with Qwen3-4B: thinking is produced and closed, answers parse, budget cut-off works, a 50-round session with one plain round-span LLM seat completes; report fault rate and measured seconds per decision. The count-reconstruction test from 9.3 passes. Run one shoe each of plain/shoe-span and coached/shoe-span and print metrics.
6. **Server + table UI.** Done. Sections 11, 12.2-12.4, in the chosen style. Check by driving it in a browser and looking: a live game with scripted seats; a live game with the LLM seat; a human seat playing a round including a split and insurance; replay of a saved run with scrubbing; all speeds; sound on and muted.
7. **Inspector.** Done. Check: prompt, streaming thinking, answer, faults, ground-truth strip and bet-vs-count chart are correct against the log for a known session; empty implant slot present.
8. **Wrap-up.** Done (README, `RESULTS.md`, glossary). README with how to run headless, live and replay; update `CONTEXT.md` if new terms appeared.

---

## 15. Out of scope for stage 1

- Any actual implant (only the `Implant` protocol and the hook points exist).
- Hi-Lo counter and Q-learner as selectable seats.
- Surrender, re-splits, side bets, multiple tables.
- Music.
- Other host models (the config allows it; only Qwen3-4B 4-bit is tested).

## 16. Open points to resolve while building

- More characters (names and outfits) will be added later by the user; keep the cast data-driven.
- **Real LLM speed**: measure in step 5; set `max_think` from it.
- **Batched plays** change what later LLM seats see within a round (section 6.5); the flag exists, the default was the user's request. Mention it wherever results from multi-LLM tables are reported.
- **4-bit quantisation** perturbs weights slightly; a future implant tuned on the 4-bit model is tied to it.
- **Persona names and looks**: defined after the style is chosen.
- Fallback-on-fault policy (retry once, then minimum bet / stand / no) was proposed by the planner and not explicitly confirmed by the user.
