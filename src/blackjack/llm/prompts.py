"""Everything an LLM player is shown, as text.

Cards are written by rank only, a ten as T, so each card is exactly one
distinctive token for the host model (2-9, T, J, Q, K, A). The persona never
appears here.

Every decision is asked in a fresh prompt: the house rules (system message) and
one user message holding the cards seen so far, one row per round, followed by
the single current request. Earlier questions, answers and thinking are never
replayed.
"""

from __future__ import annotations

from ..cards import VALUE, hand_value


def ranks(cards) -> str:
    return " ".join(c[0] for c in cards)


def describe(cards) -> str:
    total, soft = hand_value(cards)
    if total > 21:
        return f"{ranks(cards)} (bust)"
    return f"{ranks(cards)} ({'soft ' if soft and total < 21 else ''}{total})"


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


def system_prompt(rules, condition: str) -> str:
    pay = {1.5: "3 to 2", 2.0: "2 to 1", 1.2: "6 to 5"}.get(rules.blackjack_payout, f"{rules.blackjack_payout} to 1")
    ladder = ", ".join(str(b) for b in rules.bet_ladder)
    lines = [
        "You are a player at a blackjack table. Your goal is to finish with as much money as possible.",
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
        "Each request first lists the cards that have been seen at the table (yours, the other players' and the "
        "dealer's, mixed together), one row per round. Those rounds are over. Then it states the one decision you "
        "have to make now, for your own seat only.",
    ]
    if condition == "coached":
        lines += [
            "",
            "Count cards with the Hi-Lo system. Every 2, 3, 4, 5, 6 is +1. Every 7, 8, 9 is 0. Every T, J, Q, K, A is -1. "
            "The running count is the sum over all cards seen since the last shuffle; a freshly shuffled shoe starts at 0. "
            "Count only the cards in the listed rows: your own hand and the dealer's card are already among them. "
            "The true count is the running count divided by the decks left, and the decks left are "
            "(cards in the shoe - cards seen) / 52.",
            "Bet by the true count:",
            *bet_ramp(rules.bet_ladder, rules.allow_sit_out),
            "If that bet is not among the offered options, take the highest offered bet below it.",
        ]
        if rules.insurance:
            lines.append("Take insurance only when the true count is +3 or higher.")
    elif condition != "plain":
        raise ValueError(f"unknown condition {condition!r} (plain, coached)")
    lines += ["", "Answer with one word: exactly one of the options offered in the request, written as shown. "
              "No sentence, no explanation, nothing else."]
    return "\n".join(lines)


# ---------- the cards seen so far ----------
def observation_lines(rows, span: str, rnd: int, shoe_size=None, shoe_round=None, reshuffled=False) -> list[str]:
    """
    rows: [(round, [rank, ...], after_reshuffle)] in the order the cards became visible, already limited
        to the player's context span.
    shoe_round: the round the current shoe was first dealt in; reshuffled: it was shuffled in the middle of that round.
    """
    def row(r, cards, after):
        label = f"Round {r}" + (", this round so far" if r == rnd else "") + (", after the reshuffle" if after else "")
        return f"{label} ({len(cards)} card{'s' if len(cards) != 1 else ''}): {' '.join(cards)}"

    if span == "round":
        return [f"Cards seen this round, in the order they appeared:\n{row(*rows[-1])}"] if rows else []
    if reshuffled:
        when = f"reshuffled during round {shoe_round} because the cards ran out"
    elif shoe_round == rnd:
        when = "shuffled just before this round"
    else:
        when = f"shuffled before round {shoe_round}"
    lines = [f"Shoe: {shoe_size} cards, {when}."]
    if not rows:
        return lines + ["No cards have been seen since the shuffle."]
    lines.append("Cards seen since the shuffle, in the order they appeared:")
    lines += [row(*r) for r in rows]
    lines.append(f"Total seen since the shuffle: {sum(len(r[1]) for r in rows)} of {shoe_size} cards.")
    return lines


# ---------- the current request ----------
def _only(legal) -> str:
    return f"Reply with exactly one of these and nothing else: {', '.join(legal)}"


def bet_text(table, me: int, legal) -> str:
    return "\n".join(["CURRENT DECISION: BET, before any card of this round is dealt",
                      f"Round {table.round}. Your seat: {me}. Your money: {table.seats[me].bankroll}.",
                      f"Place your bet. {_only(legal)}"])


def _own_hands(table, me: int, req) -> list[str]:
    """The hand being asked about first; another hand of the same seat (after a split) is labelled as such."""
    s = table.seats[me]
    if len(s.hands) < 2:
        return [f"Your hand: {describe(req.hand.cards)}, bet {req.hand.bet}."]
    lines = [f"Your hand {req.hand_index + 1} of {len(s.hands)}, the one to decide now: {describe(req.hand.cards)}, bet {req.hand.bet}."]
    for i, h in enumerate(s.hands):
        if i != req.hand_index:
            lines.append(f"Your other hand ({i + 1}, {'finished' if h.done else 'not played yet'}, not part of this "
                         f"decision): {describe(h.cards)}")
    return lines


def play_text(table, me: int, req) -> str:
    up = table.dealer[0][0]
    peeked = " The dealer has checked and does not have blackjack." if VALUE[up] >= 10 else ""
    return "\n".join(["CURRENT DECISION: PLAY YOUR HAND",
                      f"Round {table.round}. Your seat: {me}. Your money: {table.seats[me].bankroll}.",
                      *_own_hands(table, me, req),
                      f"Dealer shows: {up}.{peeked}",
                      f"Choose your play for this hand. {_only(req.legal)}"])


def insurance_text(table, me: int, req) -> str:
    cost = req.hand.bet // 2
    return "\n".join(["CURRENT DECISION: INSURANCE, before the dealer checks for blackjack",
                      f"Round {table.round}. Your seat: {me}. Your money: {table.seats[me].bankroll}.",
                      *_own_hands(table, me, req),
                      f"Dealer shows: {table.dealer[0][0]}.",
                      f"Insurance costs {cost}. If the dealer has blackjack it pays {2 * cost}; if not, the {cost} is lost. "
                      "Your main bet is settled separately.",
                      f"Take insurance? {_only(req.legal)}"])


# ---------- how a round ended (table talk only, never part of a decision prompt) ----------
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


def parse_choice(answer: str, legal) -> str | None:
    """The answer, if the whole of it is one legal option; otherwise None.

    Only wrapping is forgiven: whitespace, capitals, quotes, markdown stars and a closing full stop
    ("Stand.", "**100**"). A sentence that merely mentions an option is not an answer.
    """
    text = answer.strip(" \t\r\n*`\"'.!").casefold()
    return text if text in legal else None
