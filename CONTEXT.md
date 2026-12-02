# LLM Implants: Blackjack

A blackjack table where language models sit as players, built as the test bed for a card-counting implant.

## Language

### Implant

**Implant**:
A small hand-built, untrained neural network attached to a host model that reads the residual stream at one layer and intervenes in the model's computation.
_Avoid_: Adapter, plugin, LoRA, probe

**Trigger**:
The part of an implant that decides at which moments it intervenes.

**Suggestion**:
An intervention where the implant writes back into the residual stream, leaving the host model free to follow it or not.
_Avoid_: Steering, nudge

**Forced token**:
An intervention where the implant dictates the host model's next output token outright.

**Implant state**:
What an implant carries from one round to the next, outside the host model's context; for card counting, the running count.
_Avoid_: Memory, hidden state

**Inspector**:
The view beside the table that shows an LLM player's context and its implant's state and activations.
_Avoid_: Debug panel, sidebar

### Conditions

**Condition**:
The setup an LLM player is run under; one of plain, coached or implanted.
_Avoid_: Mode, variant, arm

**Plain**:
The condition where the prompt says nothing about counting and there is no implant.

**Coached**:
The condition where the prompt asks the model to count cards and there is no implant.
_Avoid_: Hinted, suggested

**Implanted**:
The condition with the plain prompt plus an implant, so that counting appears to come from the model's own intuition.

**Reference counter**:
A scripted perfect Hi-Lo counter used as a measuring stick for how much counting is worth under given house rules; not a seat at the table.

**True count**:
The Hi-Lo running count divided by the decks left in the shoe; the yardstick a player's bets are scored against.

### Table

**Shoe**:
The stack of shuffled decks cards are dealt from until the next reshuffle; the span over which a count is meaningful.
_Avoid_: Deck

**Round**:
One deal at the table, from bets to payouts.
_Avoid_: Hand, game

**Context span**:
How far back an LLM player's context reaches: round-span (fresh every round) or shoe-span (everything since the last shuffle). Shoe-span is the no-implant baseline for counting unaided; implanted players use round-span.
_Avoid_: Memory mode, history

**Seat**:
A position at the table, occupied by one player.

**Player**:
Whatever makes the decisions for a seat: an LLM, with or without an implant, or a scripted or learned policy.
_Avoid_: Agent, bot (for LLM players)

**Persona**:
A seat's cosmetic character: name, look and temperament. It shapes drawn reactions and table talk, never the decisions.
_Avoid_: Character prompt, role

**Table talk**:
A short in-character line a player says, produced separately from its decisions.
_Avoid_: Banter, chat

**Decision**:
One choice a player makes: a bet size, a play (hit, stand, double, split), or taking insurance. Surrender is not offered.
_Avoid_: Move, action

**Live session**:
A table that is being played now and watched in the browser as it happens.
_Avoid_: game, match

**Replay**:
Watching a finished session again from its log, at any speed and from any round.

**Cast**:
The set of personas available to sit at the table.

