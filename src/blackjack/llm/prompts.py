"""Everything an LLM player is shown, as text.

Cards are written by rank only, a ten as T, so each card is exactly one
distinctive token for the host model (2-9, T, J, Q, K, A). The persona never
appears here.

A player's context is a conversation: the house rules (system message), then
one user message per request and the model's one-line answer to it. A user
message is a small block with a fixed layout that lists only the cards that are
new since the previous message, so every card of the shoe appears exactly once.
The answer line starts with the choice in brackets and goes on with one short
sentence; that sentence stays in the conversation and is the player's own
note of where it stands (for a counter: the running count).
"""

from __future__ import annotations

import re

from ..cards import hand_value


def ranks(cards) -> str:
    return " ".join(c[0] for c in cards)


def describe(cards) -> str:
    total, soft = hand_value(cards)
    if total > 21:
        return f"{ranks(cards)} (bust)"
    return f"{ranks(cards)} ({'soft ' if soft and total < 21 else ''}{total})"


def total_text(cards) -> str:
    """A hand as a total only: its cards have been shown before and must not be listed twice."""
    total, soft = hand_value(cards)
    return "bust" if total > 21 else f"{'soft ' if soft and total < 21 else ''}{total}"


def _signed(n: int) -> str:
    return f"+{n}" if n > 0 else str(n)


def bet_ramp(ladder, sit_out: bool) -> list[str]:
    """The reference counter's bet for every true count, as disjoint ranges.

    Same mapping as players/reference_counter.py: 0 at a true count of -1 or lower (if sitting out is
    allowed), otherwise ladder[clamp(floor(true count) - 1, 0, len(ladder) - 1)].
    """
    ladder = list(ladder)
    lines = ["- true count -1 or lower: bet 0 (sit out)"] if sit_out else []
    low = "above -1 and " if sit_out else ""
    if len(ladder) == 1:
        return lines + [f"- {'true count above -1' if sit_out else 'any true count'}: bet {ladder[0]}"]
    lines.append(f"- true count {low}below +2: bet {ladder[0]}")
    for k in range(1, len(ladder) - 1):
        lines.append(f"- true count from {_signed(k + 1)} up to, not including, {_signed(k + 2)}: bet {ladder[k]}")
    lines.append(f"- true count {_signed(len(ladder))} or higher: bet {ladder[-1]}")
    return lines


PLAYER = ("The messages you get come from the table, not from a person asking for advice. There is no \"user\": "
          "the hand is yours and the money is yours. Think in the first person (\"I have 16\").")

FORM_COACHED = """Answer in one line, in exactly this form:
[choice] Count <before> <change> = <now>. <a few words>

<before> is the count in your previous answer (0 after a shuffle), <change> is the sum for the cards in the card list of the new message, <now> is the two added up. On a BET add the true count.
Examples of the form (the numbers are made up):
[hit] Count 0 -1 = -1. 16 against a 9.
[stand] Count -1 +3 = +2. 19.
[200] Count +5 -1 = +4, true count +2.7.
[0] Count -2 -1 = -3, true count -1.7. Sitting out.
[no] Count +2 +0 = +2, true count +1.4. No insurance."""

FORM_PLAIN = """Answer in one line, in exactly this form:
[choice] <a few words of reason>

Examples of the form:
[hit] 16 against a 9.
[stand] 19.
[100] No reason to bet more.
[no] Not worth the price."""


def system_prompt(rules, condition: str) -> str:
    pay = {1.5: "3 to 2", 2.0: "2 to 1", 1.2: "6 to 5"}.get(rules.blackjack_payout, f"{rules.blackjack_payout} to 1")
    ladder = ", ".join(str(b) for b in rules.bet_ladder)
    lines = [
        "You are a player at a blackjack table. Your goal is to finish with as much money as possible.",
        PLAYER,
        "",
        f"Rules of this table: {rules.decks} deck{'s' if rules.decks != 1 else ''}, reshuffled when about "
        f"{round(100 * rules.penetration)}% of the cards have been dealt. Blackjack pays {pay}. "
        f"The dealer {'hits soft 17' if rules.dealer_hits_soft_17 else 'stands on all 17s'}. "
        f"You may double on any first two cards{', also after a split' if rules.double_after_split else ''}. "
        "You may split a pair once."
        + (" Split aces get one card each." if rules.split_aces_one_card else ""),
        "When the dealer shows an ace or a ten-value card, the dealer checks for blackjack before anyone plays.",
    ]
    if rules.insurance:
        lines.append("Insurance is offered when the dealer shows an ace, before that check. It is a separate side bet: "
                     "it costs half your bet and pays 2 to 1 if the dealer has blackjack, otherwise it is lost.")
    lines += [
        "Cards are written by rank: 2-9, T (ten), J, Q, K, A. T, J, Q and K are each worth 10. An A is worth 1 or 11.",
        f"Bets: {ladder}." + (" A bet of 0 means you sit this round out." if rules.allow_sit_out else ""),
        "",
        "Each message is one block, titled BET, YOUR TURN, INSURANCE or END, with the round number. Every block except "
        "BET has one list of cards: the cards that appeared at the table since the previous message. Each card is "
        "listed once in the whole conversation. The lines \"Your hand\" and \"Dealer shows\" only repeat cards that "
        "were listed before. An END block tells how the round ended for you; after it the table is empty, and the "
        "next BET block follows in the same message.",
    ]
    if condition == "coached":
        lines += [
            "",
            "Count cards with the Hi-Lo system. Every 2, 3, 4, 5, 6 is +1. Every 7, 8, 9 is 0. Every T, J, Q, K, A is -1. "
            "The running count is the sum over all cards seen since the last shuffle; a freshly shuffled shoe starts at 0. "
            "Your previous answer states your count so far: add to it exactly the cards in the card list of the new "
            "message, no others. \"Your hand\" and \"Dealer shows\" repeat cards you have already counted: never count "
            "a card twice. The true count is the running count divided by the decks left, and the decks left are "
            "(cards in the shoe - cards seen) / 52. Every BET block tells you how many cards have been seen.",
            "Bet by the true count:",
            *bet_ramp(rules.bet_ladder, rules.allow_sit_out),
            "If that bet is not among the offered options, take the highest offered bet below it.",
        ]
        if rules.insurance:
            lines.append("Take insurance only when the true count is +3 or higher.")
        form = FORM_COACHED
    elif condition == "plain":
        form = FORM_PLAIN
    else:
        raise ValueError(f"unknown condition {condition!r} (plain, coached)")
    return "\n".join(lines + ["", form])


# ---------- the blocks of a user message ----------
def cards_lines(new, heading="New cards:") -> list[str]:
    """new: [(label, [rank, ...])] in table order. The card list of a block; nothing if there are no cards."""
    new = [(label, cards) for label, cards in new if cards]
    if not new:
        return []
    width = max(len(label) for label, _ in new) + 1
    return [heading] + [f"  {(label + ':').ljust(width)} {' '.join(cards)}" for label, cards in new]


def hand_text(cards) -> str:
    """A hand with its total worked out, so the model never has to add card values itself."""
    return f"{ranks(cards)} = {total_text(cards)}"


def upcard_text(card) -> str:
    r = card[0]
    return f"{r} (worth 10)" if r in "TJQK" else f"{r} (worth 1 or 11)" if r == "A" else r


def _options(legal) -> str:
    return "Answer with one of: " + " ".join(f"[{x}]" for x in legal)


def bet_block(rnd: int, money: int, legal, seen=None, shoe_size=None) -> str:
    lines = [f"ROUND {rnd}: BET", f"No cards have been dealt in round {rnd} yet.", f"Your money: {money}"]
    if seen is not None:
        lines.append(f"Cards seen: {seen} of {shoe_size}")
    return "\n".join(lines + [_options(legal)])


def _own(table, me: int, req) -> list[str]:
    """The hand being asked about, in full; another hand of the same seat (after a split) on its own line."""
    s = table.seats[me]
    lines = [f"Your hand: {hand_text(req.hand.cards)}"]
    for i, h in enumerate(s.hands):
        if i != req.hand_index:
            lines.append(f"Your other hand: {hand_text(h.cards)}, {'finished' if h.done else 'not played yet'}")
    return lines + [f"Dealer shows: {upcard_text(table.dealer[0])}"]


def _peek_line(table) -> str:
    hidden = "an ace" if table.dealer[0][0] != "A" else "worth 10"
    return f"The dealer does not have blackjack (the hidden card is not {hidden}). The round goes on."


def play_block(table, me: int, req, new, peeked=False, heading="New cards:") -> str:
    n = len(table.seats[me].hands)
    title = f"ROUND {table.round}: YOUR TURN" + (f", HAND {req.hand_index + 1} OF {n}" if n > 1 else "")
    return "\n".join([title, *cards_lines(new, heading), *([_peek_line(table)] if peeked else []),
                      *_own(table, me, req), _options(req.legal)])


def insurance_block(table, me: int, req, new, heading="New cards:") -> str:
    cost = req.hand.bet // 2
    return "\n".join([f"ROUND {table.round}: INSURANCE", *cards_lines(new, heading), *_own(table, me, req),
                      f"Insurance costs {cost}. It pays {2 * cost} if the dealer has blackjack; otherwise the {cost} is lost.",
                      _options(req.legal)])


def _hand_result(h) -> str:
    bust = hand_value(h.cards)[0] > 21
    return {"win": f"won {h.delta}", "blackjack": f"blackjack, won {h.delta}", "push": "push",
            "lose": f"{'bust, ' if bust else ''}lost {-h.delta}"}.get(h.outcome, "no result")


def dealer_blackjack(table) -> bool:
    return len(table.dealer) == 2 and not table.hole_hidden and hand_value(table.dealer)[0] == 21


def own_result(table, me: int) -> tuple[str, str | None]:
    """How the round ended for this seat: its hands, and its insurance if it took any."""
    s = table.seats[me]
    if not s.hands:
        hands = "sat out"
    elif len(s.hands) == 1:
        hands = _hand_result(s.hands[0])
    else:
        hands = "; ".join(f"hand {i + 1} {_hand_result(h)}" for i, h in enumerate(s.hands))
    insurance = None
    if s.insurance:
        insurance = f"won {2 * s.insurance}" if dealer_blackjack(table) else f"lost {s.insurance}"
    return hands, insurance


def end_block(table, me: int, new, heading="New cards:") -> str:
    """How the round ended, for this seat only: the cards that were still to come, the dealer's total, its own result."""
    dealer = table.dealer
    lines = [f"ROUND {table.round}: END", *cards_lines(new, heading)]
    if len(dealer) >= 2 and not table.hole_hidden:
        lines.append("Dealer: blackjack" if dealer_blackjack(table) else f"Dealer total: {total_text(dealer)}")
    hands, insurance = own_result(table, me)
    lines.append(f"You: {hands}")
    if insurance:
        lines.append(f"Insurance: {insurance}")
    lines.append(f"Round {table.round} is over. All cards are cleared from the table.")
    return "\n".join(lines)


def shoe_block(shoe_size: int, mid_round=None, last=None) -> str:
    """last: how the round before the shuffle ended for this seat (the shuffle wipes the conversation that held it)."""
    if mid_round:
        return (f"NEW SHOE: {shoe_size} cards, shuffled in the middle of round {mid_round} because the cards ran out. "
                "Cards from before this message no longer matter.")
    return f"NEW SHOE: {shoe_size} cards" + (f"\nLast round before the shuffle: you {last}." if last else "")


def no_answer_note(kind: str, choice: str) -> str:
    did = {"bet": f"bet {choice}", "play": f"chose {choice}", "insurance": f"answered {choice}"}[kind]
    return f"You gave no valid answer to the last request. The table {did} for you."


# ---------- how a round ended, in words (table talk only, never part of a decision prompt) ----------
def _seat_label(n, me) -> str:
    return f"Seat {n} (you)" if n == me else f"Seat {n}"


def table_lines(table, me: int, final=False) -> list[str]:
    """One line per hand on the table. final=True adds how each hand ended."""
    out = []
    for n, s in table.seats.items():
        for i, h in enumerate(s.hands):
            label = _seat_label(n, me) + (f" hand {i + 1}" if len(s.hands) > 1 else "")
            line = f"{label}: {describe(h.cards)}"
            if final and h.outcome:
                line += {"win": f", won {h.delta}", "blackjack": f", blackjack, won {h.delta}",
                         "lose": f", lost {-h.delta}", "push": ", push"}[h.outcome]
            out.append(line)
    return out


def result_text(table, me: int, burned=None) -> str:
    s = table.seats[me]
    if burned:
        return f"Round {table.round} result. Nobody played. Cards dealt away: {ranks(burned)}. Your money: {s.bankroll}."
    lines = [f"Round {table.round} result.", f"Dealer: {describe(table.dealer)}", *table_lines(table, me, final=True)]
    if s.insurance:
        lines.append("Your insurance " + ("won" if len(table.dealer) == 2 and hand_value(table.dealer)[0] == 21 else "lost") + ".")
    lines.append(f"Your money: {s.bankroll}.")
    return "\n".join(lines)


# ---------- reading the answer ----------
def answer_line(answer: str) -> str:
    """The first line of what the model wrote: the choice in brackets and its few words."""
    lines = answer.strip().splitlines()
    return lines[0].strip() if lines else ""


def parse_choice(answer: str, legal) -> str | None:
    """The legal option inside the first pair of square brackets, or None.

    The choice comes first, so a line that was cut off at the answer cap still carries it.
    Only capitals and spaces inside the brackets are forgiven.
    """
    m = re.search(r"\[([^\[\]]*)\]", answer)
    if not m:
        return None
    text = m.group(1).strip().casefold()
    return text if text in legal else None


_NUM = r"[+\-−]?\s?\d+"


def _int(text: str) -> int:
    return int(text.replace("−", "-").replace(" ", "").replace("+", ""))


def count_parts(line: str) -> tuple[int, int, int] | None:
    """(before, change, now) from "Count <before> <change> = <now>", if the line has that form."""
    m = re.search(rf"count\s*:?\s*({_NUM})\s*({_NUM})\s*=\s*({_NUM})", line, re.I)
    return tuple(_int(g) for g in m.groups()) if m else None


def stated_count(line: str) -> int | None:
    """The running count a player wrote into its answer line, if it wrote one."""
    parts = count_parts(line)
    if parts:
        return parts[2]
    m = re.search(rf"(?<!true )count(?:\s+(?:is|of|at|now))*\s*[:=]?\s*(?:about\s+)?({_NUM})", line, re.I)
    return _int(m.group(1)) if m else None
