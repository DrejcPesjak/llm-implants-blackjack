# Conversation format: what went wrong and what to change

Based on one 20-round run of the conversational prompts (branch `conversation-format`, config [conversation.toml](../configs/conversation.toml), log `runs/20261203-120550-conversation`, git-ignored) and a side test of sampling penalties (`runs/penalty_probe/`). Line numbers are JSONL lines of that log. Seat 2 is the plain LLM, seat 3 the coached one. The model stays Qwen3-4B for now.

**Status, 2026-12-03:** all ten fixes are implemented on the branch (the opening bracket behind `model.open_bracket`, on by default). The text below is the proposal as written before that. Each fix says what to change, the exact wording or mechanics proposed, and how to tell from a run whether it worked.

## What the run showed

### Plain seat

| Observation | Example |
| --- | --- |
| Almost always a usable answer line (42 of 43). | `[stand] A total of 17 is strong, and standing against the dealer's 8 ...` |
| Treats the previous round's cards as still on the table when betting. | Round 17 bet, line 605: "The dealer's cards are 4 and 9, making a total of 13", answered `[1600] Bet maximum to take advantage of the dealer's low total (4+9=13)`. Round 15 bet, line 538: same with "2, 4, 9". |
| Loses its own hand after a hit. | Round 8, line 290: shown `You: 5`, `Your total: 19`, it pairs the 5 with seat 1's K, gets 15 and loops on "maybe the user has a 5 and a 14?". |
| Circles on "Dealer checked: no blackjack". | Round 13, line 467: restates "no blackjack, so the hole card is not a Ten" about ten times; the inference is also wrong (it rules out an ace). |
| Wrong card values. | Round 5, line 183: "The dealer's up card is Q (12 points)", answered `[hit] A total of 14 is weak against the dealer's 12`. |
| Round 11: no hit/stand request. | Not a problem. The dealer had blackjack (ten up, ace down), so the round ended before anyone played. |

### Coached seat

| Observation | Example |
| --- | --- |
| Stops writing the count after the first bet, then copies the form of its own earlier lines. | Round 1 bet `[100] Running count 0, true count 0.`, round 1 play `[stand] Standing on 17 against dealer's 5.` Only 5 of 45 lines contain a running count. |
| After the forced `</think>` it keeps reasoning in prose instead of writing the line. | Round 2 bet, line 47: `The running count is calculated by adding the values of the cards seen since the last shuffle. ...` 11 of 20 bets ended in the fallback this way. |
| Sometimes emits its own `</think>` right after the forced one. | Round 7 and round 9 bets, lines 235 and 309. (The runner now skips that token; before, it became the "answer".) |
| Copies a count instead of updating it. | Round 2 play, line 69, and round 5 bet, line 162: both `Running count 2, true count 2`, three rounds apart, with the real count at +2 and +1. Later lines settle on `True count is 0.` regardless of the cards. |
| Answers the wrong kind of request. | Round 2 play, line 69: `[100] Running count 2, true count 2.` to a hit/stand/double request (3 times in the run). |
| Every fallback stored a bare `[100]` or `[stand]` in the conversation. | 14 of 45 turns, which is then what the model sees as its own past answers. |

### Both seats

- **Neither thinks as the player.** 42 of 43 plain thoughts and 45 of 45 coached thoughts talk about "the user" ("The user is at a blackjack table and needs to decide ..."). The chat roles make the model an assistant advising someone, not a player holding cards.
- **Thoughts are still cut off a lot** (plain 40%, coached 64%) and each decision took about 110 seconds.
- **A round that ends just before a shuffle is never reported.** The shuffle clears the conversation, so the seat only sees its money change (round 11: 1600 gone with no explanation).

## Fixes

In the order I would do them. Fixes 1 to 4 are about the answer line and are the ones the coached seat cannot work without. Fixes 5 to 8 are about the user message. Fixes 9 and 10 are small.

### 1. Show the answer form by example in the system prompt

The model imitates what is already in the conversation, and at the start there is nothing to imitate. Replace the last paragraph of the system prompt with a fixed form and example lines.

Coached:

```
Answer in one line, in exactly this form:
[choice] Count <before> <change> = <now>. <a few words>

<before> is the count in your previous answer (0 after a shuffle), <change> is the sum of the cards
under the cards heading of the new message, <now> is their sum. On a BET add the true count.
Examples of the form (the numbers are made up):
[hit] Count 0 -1 = -1. 16 against a 9.
[stand] Count -1 +3 = +2. 19.
[200] Count +5 -1 = +4, true count +2.7.
[0] Count -2 -1 = -3, true count -1.7. Sitting out.
[no] Count +2 +0 = +2, true count +1.4. No insurance.
```

Plain:

```
Answer in one line, in exactly this form:
[choice] <a few words of reason>

Examples of the form:
[hit] 16 against a 9.
[stand] 19.
[100] No reason to bet more.
[no] Not worth the price.
```

Why "before, change, now" instead of just the count: the run's failure was copying an old number without adding anything. Writing the change makes the update a visible step, and the log can then score three things separately: did it start from its own last number, is the change right for the new cards, is the sum right.

Check: share of coached lines that contain a count (now 5 of 45; want nearly all), and the three part-scores.

### 2. The runner writes the opening bracket

After the thinking closes, whether the model closed it or the runner did, the runner inserts `[` as the first character of the answer, and the model continues from there. For seats with thinking off the `[` is appended to the prompt. The inserted token is counted as framing, like the forced `</think>`, and the stored line is `[` plus what the model wrote.

This removes three failures at once: prose after a forced close (11 of the 14 coached fallbacks), a second `</think>`, and blank answers. It does not choose anything for the model: what goes inside the brackets is still sampled freely, and an option that is not on offer still counts as a fault.

It is one forced token per answer. Earlier we ruled out constraining the answer (JSON, token masking); this is far milder, but it is a step in that direction, so it stays a separate switch (`model.open_bracket = true`) and its effect should be read off its own run.

Check: fallbacks caused by "no brackets at all" go to zero; `answer_stop` no longer shows prose cut at the cap.

### 3. Options written the way they must be answered

The request line becomes `Answer with one of: [hit] [stand] [double]` instead of `Options: hit, stand, double`. With the bet request reading `[0] [100] [200] ...` and the play request `[hit] [stand] ...`, the last thing the model reads is the exact set of tokens to choose from. This targets `[100]` answered to a play request.

Check: count of answers whose bracket holds an option of another kind of request (now 3 coached, 1 plain).

### 4. A turn without a usable answer leaves no trace in the conversation

Now a failed turn is stored as the user message plus a bare `[100]` or `[stand]`, which teaches the model that this is what its answers look like, and for the coached seat breaks the chain of counts.

Proposed: when the line has no legal choice, the fallback is executed as before, but the exchange is not stored. The cards of that message are carried over, so the next user message lists them again together with the newer ones (they have not been "used" yet, so each card is still counted once), and starts with one line saying what happened:

```
You gave no valid answer to the last request. The table bet 100 for you.
```

(or `... The table chose stand for you.`) The model's own unusable line is kept in the log only.

Check: every assistant turn in every logged prompt matches the answer form; the test that sums the cards of a conversation against the engine's count still passes with faults in the conversation.

### 5. Say when the table is empty, and name the card lists for what they are

Both bet-time confusions come from the END block of the old round sitting right above the BET block of the new one, both under the generic heading "New cards". Proposed layout:

```
ROUND 14: END
Last cards of round 14:
  Seat 1: 2 8 A 2
  Dealer: 2 4 9
Dealer total: bust
You: won 1600
Round 14 is over. All cards are cleared from the table.

ROUND 15: BET
No cards have been dealt in round 15 yet.
Your money: 993500
Cards seen: 50 of 104
Answer with one of: [0] [100] [200] [400] [800] [1600]
```

and in play turns:

```
ROUND 15: YOUR TURN
Cards dealt in round 15:          <- first play turn of the round
  ...
New cards since your last turn:   <- later play turns
  ...
```

The system prompt's sentence changes from "\"New cards\" lists every card that appeared ..." to "Every message has one list of cards. Those are the cards that appeared since the previous message; each card is listed once in the whole conversation."

Check: bet thoughts that mention the dealer's cards or total (now frequent in the plain seat); plain bets are a blunt signal since it bets 1600 anyway, so read the thoughts.

### 6. Show the whole own hand and the dealer's card on every play turn

The round 8 loop happened because the message gave one new card and a total, and the model had to recall its first two cards from an earlier turn while another seat's new card stood next to its own. Proposed:

```
ROUND 8: YOUR TURN
New cards since your last turn:
  Seat 1: K
  You:    5
Your hand: Q 4 5 = 19
Dealer shows: 4
Answer with one of: [hit] [stand]
```

This breaks the rule that every rank appears once: the hand and the upcard repeat cards from earlier lists. So the coached system prompt has to say: "Count only the cards in the card list. `Your hand` and `Dealer shows` repeat cards you have already counted." That is the trade: the play gets easier, double counting gets possible. The count part-scores of fix 1 will show whether the change number starts including the hand.

Check: play agreement with basic strategy (now 65% plain, 55% coached); the "change" part-score on play turns.

### 7. Give totals and values instead of expecting arithmetic

The system prompt already says T, J, Q and K are worth 10, and the model still wrote "Q (12 points)". Do not rely on the rule; put the value next to the card where it matters:

- `Dealer shows: Q (worth 10)`, `Dealer shows: A (worth 1 or 11)`.
- `Your hand: Q 4 5 = 19` (as in fix 6; soft hands as `A 6 = soft 17`).
- In the END block keep `Dealer total: 19`.

Check: thoughts that assign a face card a value other than 10.

### 8. Reword the blackjack check

`Dealer checked: no blackjack` reads as a clue to solve, and the model circles on what it implies. Proposed: say what it means for the player, once, and say the true implication so the model does not derive a false one:

- Ten showing: `The dealer does not have blackjack (the hidden card is not an ace). The round goes on.`
- Ace showing: `The dealer does not have blackjack (the hidden card is not worth 10). The round goes on.`

Put the line after the card list and before `Your hand`, not at the top of the block. If the loop persists, the next step is to drop the line entirely and see what is lost.

Check: "blackjack" mentions per thought on these turns (round 13: 22 and 23), and whether those thoughts finish.

### 9. Make the model the player

Add to the system prompt, right after the first sentence:

```
The messages you get come from the table, not from a person asking for advice. There is no "user":
the hand is yours and the money is yours. Think in the first person ("I have 16").
```

This may not move a habit this strong (87 of 88 thoughts). It costs two sentences. If it does nothing, leave it: the wording of the thought matters less than the decision.

Check: share of thoughts containing "the user".

### 10. Report the last round after a shuffle

When a shuffle clears the conversation, the first message of the new shoe adds one line about the round that was lost with it, without any cards (they belong to the old shoe and must not be counted):

```
NEW SHOE: 104 cards
Last round before the shuffle: you lost 1600 (the dealer had blackjack).

ROUND 12: BET
...
```

## What is deliberately left alone

- **Sampling.** Temperature 0.6, top-p 0.95, top-k 20 are the model card's values. The presence penalty stays at 0.5 as it is. The side test on the round 13 prompt (6 to 12 samples per setting) found no setting of presence (0.5 to 2.0), frequency (0.1 to 1.0) or repetition penalty (1.05 to 1.3) that stopped the circling: word-for-word repetition fell, the thoughts were cut off just as often, and the correct play was chosen less, not more. Repetition 1.3 shortened the thoughts but every answer was wrong. So the cycling is treated as a prompt problem (fixes 5 to 8 remove known triggers) and, beyond that, as a limit of this model.
- **The model.** Qwen3.5 or another model is the next thing to try for cycling and for card values, after these fixes, so that the two changes can be told apart.
- **The thinking budget.** 1,024 tokens with a forced close. The model card assumes far more room; raising it is a speed decision (about 110 seconds per decision already).
- **Round 11.** Working as intended.

## How to compare the next run with this one

Same config, same seed, 20 rounds. Run `python -m blackjack.sim.analyze` on both and compare:

| Measure | This run, plain | This run, coached |
| --- | --- | --- |
| Answer line usable | 42 of 43 | 31 of 45 |
| Thoughts cut off | 40% | 64% |
| Lines containing a count | n/a | 5 of 45 |
| Written count exactly right | n/a | 3 of 5 |
| Plays matching basic strategy | 65% | 55% |
| Bets matching the reference counter | 1 of 20 | 8 of 20 (all bets were 100) |
| Bet against true count, correlation | none (flat 1600) | none (flat 100) |

The first thing to look for is the coached seat writing a count on every line and that count being right for a whole shoe. Bets cannot follow the count before that holds.

The analysis script needs three small additions for this: the before/change/now part-scores (fix 1), the count of wrong-kind answers (fix 3), and the share of thoughts saying "the user" (fix 9).

## Run after the fixes (2026-12-03)

Same config and seed, 20 rounds, log `runs/20261203-161045-conversation-fixes` (62 minutes).

| Measure | Plain, before | Plain, after | Coached, before | Coached, after |
| --- | --- | --- | --- | --- |
| Answer line usable | 42 of 43 | 45 of 45 | 31 of 45 | 44 of 44 |
| Fallbacks | 1 | 0 | 14 | 0 |
| Answer to the wrong kind of request | 1 | 0 | 3 | 0 |
| Lines containing a count | n/a | n/a | 5 of 45 | 44 of 44 |
| Written count equals the real one | n/a | n/a | 3 of 5 | 11 of 44 |
| `<change>` right for the cards listed | n/a | n/a | n/a | 12 of 44 |
| `<before>` is its own previous count | n/a | n/a | n/a | 38 of 44 |
| Thoughts cut off | 40% | 42% | 64% | 59% |
| Plays matching basic strategy | 65% | 70% | 55% | 59% |
| Thoughts saying "the user" | 98% | 67% | 100% | 95% |
| Seconds per decision | 113 | 82 | 110 | 84 |

**What worked.** Every answer was usable: no fallbacks, no prose after a forced close, no stray `</think>`, no bet answered to a play request. The coached line always has the form, and its addition is always right. The loops the layout changes were aimed at ("5 and a 14", "no blackjack") did not appear.

**What did not.**

- The coached seat fills the form without counting. 31 of 44 lines are `Count 0 0 = 0`. On plays it reasons about the hand only and writes zeros (round 1, line 27: `[stand] Count 0 0 = 0. 17 against 5.` with a true change of +2). On bets it does not trust its zeros, recounts from round 1 and runs out (16 of 20 bet thoughts cut off). The zero lines in the history then become what it copies.
- The examples leak into the answers. The coached seat bet 200 on all 16 cut-off bets, often as `[200] Count 0 0 = 0. Bet 100.`; 200 is the bet in the system prompt's example. The plain seat answered nine bets with `[1600] I have 16 against a 9.`, the play example glued to the "I have 16" of the role sentences (line 418 onwards).
- Bets still do not follow the count (correlation -0.15 coached, -0.10 plain).

## Next changes

Three changes, to be tried one at a time against the run above.

### A. Examples that cannot be copied

The example lines are being reused word for word, numbers included. Two variants, the first one first:

1. Keep the form line, replace the example lines by one with placeholders only, and say that it is a pattern:

   ```
   Answer in one line, in exactly this form:
   [<your choice>] Count <before> <change> = <now>. <a few words>
   On a BET: [<your bet>] Count <before> <change> = <now>, true count <true count>.
   Write your own numbers in place of the <...> parts.
   ```

   Plain: `[<your choice>] <a few words of reason>`.

2. If the model then writes the angle brackets literally, go back to real examples but with values that cannot be legal answers or plausible hands at this table (a bet of `[300]` is not on the ladder, so a copied line is caught as a fault instead of being played).

Also change the role sentence so it carries no reusable phrase: "Think in the first person" without the quoted `"I have 16"`.

Check: no answer line equal to an example; the coached bet is not 200 on cut-off thoughts; no plain line containing "16 against a 9" unless that is the hand.

### B. Counting as a fixed first step

When the coached seat does tally the cards it is usually right (round 2, line 69: `Count 0 +2 = +2`); mostly it skips the step, above all on plays. Make the order explicit in the system prompt, in place of the sentence that only says what `<change>` is:

```
Do this first, every time, before thinking about your choice:
1. Take the count from your previous answer. That is <before>.
2. Go through the card list of the new message once, card by card, and write +1, 0 or -1 for each.
   Add them up. That is <change>. If the message has no card list, <change> is 0.
3. <before> + <change> is <now>.
Do not go back to earlier messages: their cards are already in <before>.
Then decide.
```

Step "do not go back" is aimed at the bet thoughts that recount the shoe from round 1.

Check: `<change>` right for the cards listed (now 12 of 44); bet thoughts cut off (now 16 of 20); the count stays right over a whole shoe.

### C. A control run that gives the change

To separate "cannot add up a dozen cards" from "cannot carry and use a count": a third condition, not a replacement for coached, in which the table does step 2 itself. Each card list ends with a line

```
Hi-Lo sum of these cards: +2
```

and the system prompt says to use it as `<change>`. The seat still has to carry `<before>` from its own last answer, add, work out the true count and bet by the ramp. Name it as a separate condition (for example `coached-sum`) so its results are never mixed with the coached seat's.

Read it like this:

- If its count is right and its bets follow the true count, the remaining problem in the coached seat is the tally (B), and the model can do the rest.
- If its count is right and its bets still do not follow it, the problem is using the count: the true-count division or the ramp.
- If its count is wrong even with the sum given, the model does not carry a number across turns reliably, and the scratchpad idea itself needs rethinking for this model.
