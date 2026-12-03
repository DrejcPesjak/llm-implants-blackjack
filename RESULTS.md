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
- **Retries drove the coached bets.** 28 of the coached seat's 40 bets came from the no-thinking retry. Those retries returned 1600 on 22 decisions and 100 on six. The seat bet 100 on eight completed thoughts and seven cut-off thoughts.
- **Stand dominated plays** at 87 of 120. That total includes actions the model chose and actions the harness supplied after a parser fault.
- **The old parser changed five plays.** All 20 faulted first answers parse with the current parser. Fifteen started with `Stand.`, so the fallback stand preserved the action. Five started with `Double.`, so the fallback changed the action. [Example](runs/20261201-224341-conditions/events.jsonl#L389)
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

Under this prompt and harness, the 1024-token baseline still failed to track the count reliably. The two runs also used different parser versions, and different actions changed which cards were dealt. Replay the same decisions to isolate the effect of the budget.

## 5. LLM trace audit

The examples come from the two 40-round Qwen3-4B conditions runs above. The categories identify where to investigate first. Several failures could have more than one cause.

### Model capability

- **Repetition within one thought.** Seat 2 repeated “Wait, the user is placing a bet, so the dealer's card is the one that's up” nine times in one bet trace. It eventually ran out of thinking budget. [Run B, round 18](runs/20261202-004947-conditions-think1024/events.jsonl#L628)
- **Errors applying a rule spelled out in the prompt.** The coached model tagged both `3` and `6` as zero while reciting the Hi-Lo rules. Another completed trace used its previous max bet as evidence that the count was high and bet 1600 again at a true count of −5.778. These are failures under the current prompt. A short rank-list task would help tell apart trouble with the calculation and trouble locating the relevant cards. [Run B, round 3](runs/20261202-004947-conditions-think1024/events.jsonl#L81) · [Run B, round 25](runs/20261202-004947-conditions-think1024/events.jsonl#L894)
- **Strategy errors after a complete thought.** Seat 1 said basic strategy calls for hitting hard 14 against a dealer 6 and submitted `hit`. There was no cutoff or retry. This is worth measuring separately from card counting and output formatting. [Run B, round 11](runs/20261202-004947-conditions-think1024/events.jsonl#L383) · [Basic strategy](src/blackjack/players/basic_strategy.py#L37)

### Context and prompts

- **Repeated snapshots obscure which cards to count.** The final round summaries in all 80 coached bet prompts were enough to reconstruct the count at the bet. One prompt had 68 cards in the summaries plus 110 rank mentions in earlier snapshots. The model reused old dealer cards as the current upcard, answered `stand` to a bet question, and sometimes claimed it lacked the information to bet. Give it one list of newly exposed ranks per completed round and clearly label the current request `BET — before the deal`. [Run B, wrong task](runs/20261202-004947-conditions-think1024/events.jsonl#L824) · [Run B, missing upcard claim](runs/20261202-004947-conditions-think1024/events.jsonl#L1236) · [Run B, repeated snapshots](runs/20261202-004947-conditions-think1024/events.jsonl#L894)
- **The active split hand competes with the other hand.** Asked about hand 2, `3 2 6` for 11, the model used the older `3 2` total, considered both hands, and submitted `stand`, the action it had chosen for hand 1. Put the active hand first and mark other hands as complete when applicable. [Run A, round 40](runs/20261201-224341-conditions/events.jsonl#L1502)
- **A public dealer peek result is missing from the play prompt.** The model weighed the chance that the dealer had blackjack after the engine had already ruled it out. Include the outcome of the check once it has happened, without revealing the hole card. [Run B, peek](runs/20261202-004947-conditions-think1024/events.jsonl#L585) · [Run B, subsequent play](runs/20261202-004947-conditions-think1024/events.jsonl#L591) · [Play prompt](src/blackjack/llm/prompts.py#L81)
- **Some table rules are implicit.** One trace treated insurance as a 1:1 bet and mixed its expected value with that of the main wager. Another used J=11, Q=12, K=13 and A=14. The prompt gives the insurance cost and names the ranks. Spell out that insurance pays 2:1 profit as a separate wager, face cards are worth ten, and aces count as 1 or 11. Then test whether the errors persist. [Run B, insurance](runs/20261202-004947-conditions-think1024/events.jsonl#L358) · [Run A, face-card values](runs/20261201-224341-conditions/events.jsonl#L389) · [System prompt](src/blackjack/llm/prompts.py#L30) · [Engine insurance payout](src/blackjack/engine.py#L260)
- **The coached bet ramp can be read two ways.** “Bet the minimum when the true count is +1 or less” overlaps with “Bet 0 when the true count is -1 or less.” The middle rungs and flooring rule are also implicit. This is a prompt defect. The traces do not isolate its effect. Use disjoint ranges and state the exact mapping if agreement with the reference counter is the metric. [Coached prompt](src/blackjack/llm/prompts.py#L44) · [Reference bet rule](src/blackjack/players/reference_counter.py#L40)

### How we use the model

- **We ask it to maintain a count without carrying forward its computed state.** In shoe-span mode we keep the rules, table results, and actions while dropping the scratch work. In round-span mode the separate round reset also clears the previous result. A testable alternative is to let the model write a small state with its running count and cards seen after each round, carry that state to the next request, and clear it at shuffle. Compare that with a compact event history and with retaining selected calculation steps. A stale or wrong count can propagate, so measure per-round count error as well as bets. Keep any engine-supplied count in a separate control condition. We have yet to test whether retaining model-written state helps. [Context commit](src/blackjack/players/llm_player.py#L119) · [Context resets and results](src/blackjack/players/llm_player.py#L124)
- **Forcing the end of thinking can leave the model without a decision.** In run B, 26 of 85 cut-off decisions needed retries, compared with 12 of 178 completed decisions. After a cutoff, the first answer sometimes starts another explanation about the count, gives a play action to a bet request, or gives a valid choice. The inspected fragments do not show a clear case of the answer literally finishing the cut-off sentence. The retry switches thinking off and includes the invalid answer, so a successful retry provides weak evidence about the original thought. On fixed decisions, compare a fresh answer-only retry and candidate-constrained final answers. [Run B, incomplete answer](runs/20261202-004947-conditions-think1024/events.jsonl#L572) · [Forced thinking close](src/blackjack/llm/runner.py#L175) · [Retry construction](src/blackjack/players/llm_player.py#L49)

### Code and measurement

- **The bet parser can turn an intermediate number into an action.** Run B recorded three coached sit-outs from prose mentioning a running count of zero. In round 7 the model's thought concluded that the wager should be 100. Its raw answer mentioned a zero count, and the parser extracted `0` without retrying. Require a standalone legal wager after currency normalization. Preserve explicit action prefixes such as `Double.` for play responses. Log the first answer, retry result, and fallback action separately. [Run B, round 7](runs/20261202-004947-conditions-think1024/events.jsonl#L245) · [Parser](src/blackjack/llm/prompts.py#L104)
- **The answer cap clips wagers independently of the thinking cap.** Two run A first answers ended with partial numbers, `bet 160` and `gains. 16`, before retrying to `1600`. Both fragments consume all 12 nonblank answer tokens under the local Qwen tokenizer. The log has a thinking-budget flag but no answer stop reason. Record the answer-budget hit separately and test candidate-constrained answers before picking a larger cap. [Run A, partial wager 1](runs/20261201-224341-conditions/events.jsonl#L537) · [Run A, partial wager 2](runs/20261201-224341-conditions/events.jsonl#L821) · [Answer cap and metadata](src/blackjack/llm/runner.py#L192)
- **Forced delimiter whitespace inflates the thinking-token metric.** Qwen tokenizes the forced close into a newline, `</think>`, and trailing newlines. The leading newline goes through the thinking counter, which explains the logged 513 and 1025 tokens at budgets of 512 and 1024. Track forced framing separately from tokens generated by the model. [Delimiter](src/blackjack/llm/runner.py#L57) · [Thinking counter](src/blackjack/llm/runner.py#L175)
- **Sampling settings can be ignored in a reused process.** The runner cache keys on model, quantization, and device. A local check requested seed 11 at temperature 0.2 and then seed 99 at 0.8. Both calls returned the same runner, still set to 11 and 0.2. The runner also owns the sampling generator, so reuse continues its existing random stream. Separate model caching from run-level sampling state before benchmarking multiple settings in one process. This check does not establish that the saved runs hit this problem. [Runner cache](src/blackjack/llm/runner.py#L223) · [Generator setup](src/blackjack/llm/runner.py#L64)

First fix action parsing and stop-reason logging, then replay identical bet, play, and insurance requests with the original and simplified prompts. Compare count error, agreement with basic strategy or the reference bet ramp, invalid first answers, and changes made by retry or fallback. Test model-written state as its own variant so we can see whether it helps beyond simplifying the prompt.

## 6. Runs after the LLM call fixes

Two runs with fresh per-decision prompts, strict answers and logged stop reasons, at a 1024-token thinking budget: one coached seat for 40 rounds, and a plain plus a coached seat for 20. Full write-up: [notes/llm-call-fixes-runs.md](notes/llm-call-fixes-runs.md).

- A finished thought now gives a clean answer (32 of 32), and all 17 finished coached bets match the reference counter.
- About 80% of thoughts hit the cap, because the model recounts every listed card on every decision, plays included. Past roughly 25 listed cards no coached bet finished.
- The answer-only retry then decided most choices and said 1600 on 59 of 60 bets, so the coached bet correlation is still negative (-0.27 and -0.20).

Next: carry a running count forward instead of recounting, stop the recount on plays, and replace the answer-only retry.
