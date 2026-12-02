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

Same config and seed as run A with `--set model.max_think=1024`, and with the parser fix. Log: `runs/20261202-004947-conditions-think1024`. The run took 4 h 12 min, about 6.3 minutes per round.

| Seat | Rounds played | Wagered | Net | Edge (std. error) | Bet vs true count | Plays matching basic strategy |
|---|---|---|---|---|---|---|
| 1 LLM plain, round-span | 40 | 64,000 | -32,000 | -50% (22) | constant bet | 45% of 44 |
| 2 LLM plain, shoe-span | 40 | 63,200 | -19,200 | -30% (17) | -0.08 | 58% of 55 |
| 3 LLM coached, shoe-span | 27 (sat out 13) | 8,700 | -2,250 | -26% (32) | -0.42 | 66% of 32 |
| 4 Basic strategy | 40 | 4,000 | -450 | -11% (16) | constant bet | 100% of 57 |
| 5 Reference counter | 21 (sat out 19) | 2,800 | -450 | -16% (27) | +0.79 | 93% of 28 |

The cards differ from run A after the first plays (different choices draw different cards), so money is not comparable between the runs; behaviour is.

Bets placed:

| Seat | 0 | 100 | 800 | 1600 |
|---|---|---|---|---|
| 1 plain, round-span | | | | 40 |
| 2 plain, shoe-span | | | 1 | 39 |
| 3 coached, shoe-span | 13 | 23 | | 4 |

Mean bet by floored true count:

| Seat | -2 | -1 | 0 | +2 | +3 |
|---|---|---|---|---|---|
| 3 coached | 395 | 100 | 53 | 100 | 50 |
| 5 counter | 0 | 100 | 100 | 200 | 400 |

Play choices:

| Seat | Stand | Hit | Double | Split |
|---|---|---|---|---|
| 1 plain, round-span | 19 | 9 | 15 | 1 |
| 2 plain, shoe-span | 33 | 17 | 3 | 2 |
| 3 coached, shoe-span | 22 | 6 | 3 | 1 |

Insurance (offered 4 times): seat 1 took it 3 times, seat 2 twice, seat 3 never.

### How the model coped

| Seat | Kind | Decisions | Cut off | Retries | Faults | Mean thinking tokens | Mean seconds | Longest prompt (tokens) |
|---|---|---|---|---|---|---|---|---|
| 1 plain, round | bet | 40 | 0 | 2 | 0 | 267 | 56.0 | 566 (all kinds) |
| 1 plain, round | play | 44 | 22 | 7 | 0 | 809 | 61.2 | |
| 1 plain, round | insurance | 4 | 2 | 0 | 0 | 909 | 56.2 | |
| 2 plain, shoe | bet | 40 | 12 | 10 | 0 | 602 | 56.0 | 2239 (all kinds) |
| 2 plain, shoe | play | 55 | 16 | 1 | 0 | 649 | 55.3 | |
| 2 plain, shoe | insurance | 4 | 4 | 0 | 0 | 1025 | 56.2 | |
| 3 coached, shoe | bet | 40 | 21 | 16 | 0 | 801 | 56.0 | 2244 (all kinds) |
| 3 coached, shoe | play | 32 | 4 | 2 | 0 | 578 | 59.1 | |
| 3 coached, shoe | insurance | 4 | 4 | 0 | 0 | 1025 | 56.2 | |

Overall: 263 LLM decisions, 85 cut off (32%), 38 retried (14%), 0 faults.

### Run A against run B

| | A (budget 512) | B (budget 1024) |
|---|---|---|
| Thoughts cut off | 61% | 32% |
| Retries | 28% | 14% |
| Faults | 8% (parser bug) | 0 |
| Seconds per decision | about 26 | about 57 |
| Minutes per round | about 2 | about 6.3 |
| "Stand" share of plays | 73% | 57% |
| Coached seat: bets of 1600 | 25 of 40 | 4 of 40 |
| Coached seat: bet vs true count | -0.37 | -0.42 |
| Coached seat: plays matching basic strategy | 49% | 66% |

### What this run shows

- **Doubling the budget halves the cut-offs and doubles the time.** A third of the thoughts still run out at 1024 tokens. All insurance thoughts of the shoe-span seats did, and so did half of the coached seat's bets.
- **The coached seat now bets small, but not by the count.** It followed the stated rule's safe end: 100 on 23 rounds, sat out 13. Its bets do not rise with the true count (-0.42 correlation; mean bet 50 to 100 at +2 and +3, where the reference counter bets 200 to 400).
- **It does not manage to count.** Of its 40 bet thoughts 19 finished. In none of them did it reach a correct mid-shoe count. Typical endings: "the count is zero ... so bet 100" right after a shuffle (correct only there), "without knowing the exact count, it's hard to say", "the user hasn't provided the count. Therefore, the answer is 100", or guesses from recent losses ("the previous rounds had losses, so maybe the count is negative. Hence, the answer is 0"). The cut-off thoughts are the ones that tried to add up the cards of the shoe one by one and ran out of tokens.
- **It sometimes loses track of which question was asked.** Three finished bet thoughts ended on a play ("standing is the best choice"), and the retry then supplied the bet.
- **Plain seats still bet the maximum** every round (79 of 80 bets), with or without the shoe history.
- **Plays improve with room to think** (the coached seat matches basic strategy on 66% of plays, up from 49%), but stay far from the 100% of the table.

This is the baseline the implant is meant to change: told the Hi-Lo rule and shown every card, the model cannot keep the count by thinking within 1024 tokens. A budget of 1024 is the better setting for runs where behaviour matters; 512 is only useful for quick checks of the plumbing.
