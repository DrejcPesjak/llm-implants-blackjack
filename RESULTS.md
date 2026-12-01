# Results so far

Measured numbers from the runs done while building stage 1. Raw logs are in `runs/` (not in git); every table here can be recomputed with `python -m blackjack.sim.metrics runs/<session>`.

Machine: RTX 3070 Laptop (8 GB), `Qwen/Qwen3-4B` in 4-bit (3.1 GB of VRAM), about 22 generated tokens per second.

Terms: **edge** = net result / sum of initial bets. **Cut off** = the thought reached the thinking budget and was closed by force. **Retry** = the first answer named no legal option, so the model was asked again with thinking off. **Fault** = the retry also failed and the fallback was used (minimum bet / stand / no).

---

## 1. Rules sweep (scripted players only)

`python -m blackjack.sim.sweep`, 4,000,000 rounds per table, full table in `runs/sweep/results.md`.

Sanity check: flat basic strategy on 6 decks, 3:2, measures -0.50% to -0.62%, the textbook value.

Edge of the reference counter (Hi-Lo), 5 seats, blackjack pays 3:2, standard error about 0.1:

| Decks | Dealt | Flat basic | Counter, bets 100-800 | Counter, bets 0-1600 with play deviations |
|---|---|---|---|---|
| 6 | 75% | -0.55% | +0.39% | +1.29% |
| 2 | 75% | -0.5% | +1.33% | +2.66% |
| 2 | 90% | -0.5% | +1.90% | +3.82% |
| 1 | 75% | -0.5% | | +4.02% |

Best cell overall: 1 deck, 90% dealt, 2 seats, blackjack pays 2:1: +8.46% (flat basic is already +1.80% there). A 10-20% edge is not reachable with anything that is still blackjack.

**Chosen house rules:** 2 decks, 75% dealt, 3:2, bets 0 / 100 / 200 / 400 / 800 / 1600. Counter +2.7%, flat basic -0.5%, about 5.5 rounds per shoe at 5 seats.

---

## 2. Smoke run: one plain LLM seat, 6 rounds

`runs/20261201-223951-smoke`, config `configs/default.toml`, thinking budget 512, bankroll 10,000. First run with the real model; the prompt did not yet ask for short thinking.

| Decision kind | Count | Cut off | Mean thinking tokens | Mean seconds |
|---|---|---|---|---|
| Bet | 6 | 0 | 258 | 12.5 |
| Play | 4 | 4 | 513 | 24.0 |
| Insurance | 1 | 1 | 513 | 25.6 |

- No retries, no faults.
- Bet 1600 on all six rounds; finished at 4,400 of 10,000.
- Plays: stand 3, hit 1; 1 of 4 matched basic strategy.

---

## 3. Conditions run A: thinking budget 512, 40 rounds

`runs/20261201-224341-conditions`, config `configs/conditions.toml`, seed 11, bankroll 1,000,000 each, 7 shuffles. Three LLM seats on the same weights, batched, next to basic strategy and the reference counter. Took 112 minutes.

Because first plays are batched, the LLM seats decide their first play without seeing each other's hits in that round.

### Money and behaviour

| Seat | Rounds played | Wagered | Net | Edge (+/- s.e.) | Bet vs true count | Plays matching basic |
|---|---|---|---|---|---|---|
| 1 LLM plain, round-span | 40 | 64,000 | -19,200 | -30% (20) | constant bet | 53% of 36 |
| 2 LLM plain, shoe-span | 40 | 62,400 | -800 | -1% (20) | -0.02 | 49% of 39 |
| 3 LLM coached, shoe-span | 40 | 41,500 | -8,150 | -20% (19) | -0.37 | 49% of 45 |
| 4 Basic strategy | 40 | 4,000 | +800 | +20% (18) | constant bet | 100% of 51 |
| 5 Reference counter | 21 (sat out 19) | 3,400 | +1,600 | +47% (28) | +0.72 | 95% of 22 |

Forty rounds say nothing about edge (standard errors near 20 points). The behaviour columns are the informative ones.

Bets placed:

| Seat | 100 | 800 | 1600 |
|---|---|---|---|
| 1 plain, round-span | | | 40 |
| 2 plain, shoe-span | | 2 | 38 |
| 3 coached, shoe-span | 15 | | 25 |

Mean bet by floored true count:

| Seat | -2 | -1 | 0 | +1 | +3 | +4 |
|---|---|---|---|---|---|---|
| 3 coached | 1363 | 1600 | 421 | 1600 | 1600 | 100 |
| 5 counter | 0 | 100 | 100 | 100 | 400 | 800 |

Play choices:

| Seat | Stand | Hit | Double | Split |
|---|---|---|---|---|
| 1 plain, round-span | 23 | 2 | 11 | |
| 2 plain, shoe-span | 30 | 3 | 5 | 1 |
| 3 coached, shoe-span | 34 | 9 | | 2 |

Insurance (offered 6 times): seats 1 and 2 took it twice each, seat 3 never. It was never correct to take.

### How the model coped

| Seat | Kind | Decisions | Cut off | Retries | Faults | Mean thinking tokens | Mean seconds | Longest prompt (tokens) |
|---|---|---|---|---|---|---|---|---|
| 1 plain, round | bet | 40 | 2 | 1 | 0 | 269 | 24.3 | 257 |
| 1 plain, round | play | 36 | 34 | 18 | 14 | 498 | 27.3 | 516 |
| 1 plain, round | insurance | 6 | 6 | 0 | 0 | 513 | 26.4 | 348 |
| 2 plain, shoe | bet | 40 | 22 | 15 | 0 | 434 | 24.3 | 1959 |
| 2 plain, shoe | play | 39 | 32 | 6 | 3 | 492 | 27.2 | 2076 |
| 2 plain, shoe | insurance | 6 | 6 | 0 | 0 | 513 | 26.4 | 1979 |
| 3 coached, shoe | bet | 40 | 32 | 28 | 0 | 462 | 24.3 | 2158 |
| 3 coached, shoe | play | 45 | 19 | 4 | 3 | 415 | 26.4 | 2249 |
| 3 coached, shoe | insurance | 6 | 4 | 0 | 0 | 431 | 26.4 | 2115 |

Seconds are per batch, so the three seats share them: a decision waits for the slowest thought in its batch.

Overall: 258 LLM decisions, 157 cut off (61%), 72 retried (28%), 20 faults (8%).

### What this run shows

- **The 512-token budget is too small.** Most thoughts were cut off mid-sentence. After a cut-off the first answer is often not an answer ("stand" to a bet request 15 times, or the start of a sentence), and the retry runs with thinking off.
- **So the bets are mostly not considered bets.** 28 of the coached seat's 40 bets came from the no-thinking retry, and the retry almost always said 1600. Its 15 bets of 100 are the ones where the thought finished; they did not track the count (the thought typically ran out while re-adding the cards of the shoe).
- **"Stand" dominates plays** (87 of 120) for the same reason: it is what the model says after an unfinished thought.
- **All 20 faults were a parser bug**, since fixed: answers such as "Stand. Your hand is a strong 17, and the" were rejected because of the full stop. With the fix every one of them parses. The fallback for a play is "stand", which is what the model had said, so the play results are unaffected.
- **Plain seats bet the maximum** nearly every round, with or without the shoe's history in context.
- The reference counter behaves as designed even in 40 rounds: it sat out 19 rounds and its bet follows the true count (+0.72).

---

## 4. Conditions run B: thinking budget 1024, 40 rounds

Same config and seed as run A with `--set model.max_think=1024`, and with the parser fix. Results are added below when the run finishes.
