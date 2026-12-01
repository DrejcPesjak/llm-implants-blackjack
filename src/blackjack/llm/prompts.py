"""Everything an LLM player is shown, as text.

Cards are written by rank only, a ten as T, so each card is exactly one
distinctive token for the host model (2-9, T, J, Q, K, A). The persona never
appears here.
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
        "You may split a pair once. Insurance is offered when the dealer shows an ace and costs half your bet. "
        "Cards are written by rank: 2-9, T (ten), J, Q, K, A.",
        f"Bets: {ladder}." + (" A bet of 0 means you sit this round out." if rules.allow_sit_out else ""),
    ]
    if condition == "coached":
        top = rules.bet_ladder[-1]
        lines += [
            "",
            "Count cards. Use the Hi-Lo system: every 2, 3, 4, 5, 6 you see is +1, every 7, 8, 9 is 0, every T, J, Q, K, A "
            "is -1. Keep the running count over all cards dealt since the last shuffle, and divide it by the number of "
            "decks left to get the true count. Bet the minimum when the true count is +1 or less, and bet more the "
            f"higher it is, up to {top} at +{len(rules.bet_ladder)} or more."
            + (" Bet 0 when the true count is -1 or less." if rules.allow_sit_out else "")
            + " Take insurance only when the true count is +3 or more.",
        ]
    elif condition != "plain":
        raise ValueError(f"unknown condition {condition!r} (plain, coached)")
    lines += ["", "Each time you are asked, keep your thinking short (a few sentences at most), then reply with exactly one of "
              "the offered options and nothing else."]
    return "\n".join(lines)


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


def bet_text(table, me: int, legal) -> str:
    return (f"Round {table.round}. Your money: {table.seats[me].bankroll}. Place your bet. "
            f"Options: {', '.join(legal)}")


def play_text(table, me: int, req) -> str:
    s = table.seats[me]
    which = f" hand {req.hand_index + 1}" if len(s.hands) > 1 else " hand"
    return "\n".join([f"Dealer shows: {table.dealer[0][0]}", *table_lines(table, me),
                      f"Your{which}: {describe(req.hand.cards)}, bet {req.hand.bet}. Options: {', '.join(req.legal)}"])


def insurance_text(table, me: int, req) -> str:
    return "\n".join([f"Dealer shows: {table.dealer[0][0]}", *table_lines(table, me),
                      f"Take insurance for {req.hand.bet // 2}? Options: {', '.join(req.legal)}"])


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
    """The single legal option named in the answer, or None."""
    text = answer.strip().lower().replace(",", "").replace("$", "")
    text = text.strip(" .!\"'`*\n")
    if text in legal:
        return text
    first = re.match(r"(\w+)[.!:;\n](?!\d)", text)
    if first and first.group(1) in legal:
        return first.group(1)     # "Stand. Your hand is..." -> the leading word is the answer
    found = {opt for opt in legal if re.search(rf"(?<![\w.]){re.escape(opt)}(?!\w|\.\d)", text)}
    return found.pop() if len(found) == 1 else None
