# Runs after the LLM call fixes

Two runs on 2026-12-02 with the changes from [the handoff](llm-call-fixes.md) in place. Qwen3-4B 4-bit, RTX 3070 Laptop (8 GB), seed 11, bankroll 1,000,000, `max_think = 1024`, `max_answer = 32`, temperature 0.6, `presence_penalty = 0.5`. Logs are under `runs/` (git-ignored); line numbers below are JSONL lines.

| | Run 1 | Run 2 |
| --- | --- | --- |
| Config | [fixes-1llm.toml](../configs/fixes-1llm.toml) | [fixes-2llm.toml](../configs/fixes-2llm.toml) |
| Log | `runs/20261202-185100-fixes-1llm` | `runs/20261202-200243-fixes-2llm` |
| Rounds | 40 | 20 |
| LLM seats | seat 3: coached, shoe-span | seat 2: plain, shoe-span; seat 3: coached, shoe-span (batched) |
| Other seats | basic, random, basic, reference counter | basic, basic, reference counter |
| Wall time | 72 min | 46 min |

**Short version:** the formatting problems are gone and a finished thought is reliable, but about 80% of thoughts hit the 1,024-token cap, so most executed choices came from the answer-only retry, and that retry is not a usable policy.

## What was implemented before these runs

From the handoff, following its raw Q&A first:

- Every decision is a fresh prompt: system message plus one user message. No earlier questions, answers or thinking.
- The user message lists the cards seen as one row of ranks per round, then one labelled request (`CURRENT DECISION: BET ...`) ending in "Reply with exactly one of these and nothing else: ...". No other seats' hands or payouts.
- "Keep your thinking short" removed; the system prompt ends with "Answer with one word ...".
- The whole answer must be one legal option. Wrapping whitespace, capitals, quotes, stars and a closing full stop are forgiven (`Stand.` passes; the handoff wanted it rejected). The answer cap is 32 tokens, whitespace counted.
- A thought that reaches `max_think` ends the attempt with no answer (`model.force_close = true` restores the forced close). After a cut-off thought, a cut-off answer or an invalid answer: one answer-only call on the same inputs, then the fallback.
- Every attempt is logged with stop reasons and token counts; `origin` says whether the executed choice came from the first attempt, the retry or the fallback.
- `presence_penalty` on the thinking phase; sampling settings and random stream are per session, weights shared.
- Coached bet ramp as disjoint ranges equal to the reference counter; insurance as a separate 2:1 side bet; card values and the dealer's peek result stated.

Not implemented: the offline replay harness (handoff section 3), the scratchpad variant and other models (section 4).

## Numbers

| | Run 1 coached | Run 2 plain | Run 2 coached |
| --- | --- | --- | --- |
| Decisions | 80 | 42 | 43 |
| Thought finished, answer accepted | 15 | 7 | 10 |
| Thought cut off, answer-only retry decided | 63 | 35 | 31 |
| Fallback | 2 | 0 | 2 |
| Mean thinking tokens | 956 | 947 | 942 |
| Seconds from request to choice | 54 | 64 | 64 |
| Bet vs true count | −0.27 | flat 1600 | −0.20 |
| Plays matching basic strategy | 32% of 37 | 38% of 21 | 36% of 22 |
| Net | −8,350 | +1,600 | +600 |

Reference counter in the same runs: +0.66 and +0.79 bet correlation. Money over 20 to 40 rounds is noise.

Coached bets by how many cards the prompt listed (both runs together):

| Cards listed | Thought finished |
| --- | --- |
| 0 (fresh shoe) | 12 of 12 |
| 1 to 25 | 5 of 13 |
| 26 to 45 | 0 of 14 |
| 46 or more | 0 of 21 |

## What works

- **Finished thoughts give clean answers.** All 32 finished first attempts answered with just the option (`100`, `stand`, `no`). No sentences, no partial numbers, no play action given to a bet request.
- **When the coached model finishes, it is right.** All 17 finished coached bets match the reference counter. Twelve are fresh-shoe bets (count 0, bet 100); the evidence is the five with cards listed: run 1 rounds 7, 19, 31 and run 2 rounds 7, 13. In run 1 round 7 it counted 12 cards to −2, divided by 1.769 decks, got −1.13 and bet 0, which is the engine's true count exactly. [Run 1, round 7](../runs/20261202-185100-fixes-1llm/events.jsonl#L243)
- **Some cut-off thoughts had the right count too.** In run 1 round 2 the thought reached "True count is 2 / 1.71 ≈ 1.17" (engine: 1.169) and ran out while rechecking. [Run 1, round 2](../runs/20261202-185100-fixes-1llm/events.jsonl#L45)
- **No task or seat confusion seen.** No thought treated another seat's result as its own or reused an old upcard.
- **Little looping in the coached seat.** At most two or three repeats of one long sentence per thought. The plain seat still repeats itself (one thought repeats a sentence seven times).

## What is broken

- **Recounting the shoe does not fit in the budget.** The model lists every card, adds them step by step, then rechecks, so 1,024 tokens cover roughly 25 cards (see the table above). Past the second round of a shoe no coached bet finished.
- **It recounts on plays too.** In run 1, 32 of 37 play thoughts recounted the shoe, including for Q J (20) against a ten. Only 2 of 37 plays finished. [Run 1, round 8](../runs/20261202-185100-fixes-1llm/events.jsonl#L295)
- **The answer-only retry is a bad decider.** For bets it said 1600 on 59 of 60 retries; none of the 43 coached retry bets matched the reference. For plays it mostly said `double` or `stand`, about 28% agreement with basic strategy. This is what makes the bet correlation negative.
- **All four fallbacks are one pattern:** a coached play retry that began writing `true count: (35 - 26) / ...` and hit the 32-token answer cap. [Run 1, round 21](../runs/20261202-185100-fixes-1llm/events.jsonl#L782)
- **The plain seat also runs out,** trying to work out remaining-card probabilities from the rows, and bets 1600 every round. [Run 2, round 20](../runs/20261202-200243-fixes-2llm/events.jsonl#L753)
- **Counting slips still occur in long thoughts:** `3 (0)`, `8: +1`, `3 (-1)`, and one running total that drifted to −22.

## What these runs cannot tell

- Why the cut-off rate rose from 32% (run B in [RESULTS.md](../RESULTS.md#4-conditions-run-b-thinking-budget-1024-40-rounds)) to about 80%. Three things changed together: "keep your thinking short" was dropped, the presence penalty was added, and the model now attempts the full count instead of getting lost before it.
- Whether the presence penalty helps or hurts. There is no run with it off.
- Anything about edge. The samples are far too small.
- The seat mix, seeds' card order and prompts all differ from runs A and B, so the comparison with them is indicative only.

## Next steps, in order

1. **Carry the count forward instead of recounting.** A model-written running count per shoe, with only the newly seen cards shown, keeps each decision at one round of cards, which is the size it gets right. The Q&A held the scratchpad back "if all other things fail"; these runs are that evidence. (Handoff section 4.)
2. **Stop the recount on plays.** Tell the coached seat the count is for bets and insurance only, or leave the card rows out of play prompts.
3. **Replace the answer-only retry.** A second thinking attempt, or going straight to the fallback, is more honest than a no-thinking 1600.
4. Then the replay harness (handoff section 3), to separate the effects of the penalty, the prompt wording and the budget on identical decisions.

Raising `max_think` to 2,048 only moves the wall to about 50 cards at roughly two minutes per decision.
