"""Basic strategy for multi-deck, dealer stands on soft 17, double after split, no surrender."""

from ..cards import VALUE, hand_value
from .base import Player, min_bet_choice


def basic_play(cards, up_value: int, legal) -> str:
    """up_value: 2..11 (ace = 11)."""
    total, soft = hand_value(cards)
    up = up_value
    can_double = "double" in legal
    if "split" in legal:
        v = VALUE[cards[0][0]]
        if (v == 11 or v == 8
                or (v == 9 and up not in (7, 10, 11))
                or (v == 7 and up <= 7)
                or (v == 6 and up <= 6)
                or (v == 4 and up in (5, 6))
                or (v in (2, 3) and up <= 7)):
            return "split"
    if soft:
        if total >= 19:
            return "stand"
        if total == 18:
            if 3 <= up <= 6:
                return "double" if can_double else "stand"
            return "stand" if up in (2, 7, 8) else "hit"
        if total == 17:
            d = 3 <= up <= 6
        elif total >= 15:
            d = 4 <= up <= 6
        else:
            d = 5 <= up <= 6
        return "double" if d and can_double else "hit"
    if total >= 17:
        return "stand"
    if total >= 13:
        return "stand" if up <= 6 else "hit"
    if total == 12:
        return "stand" if 4 <= up <= 6 else "hit"
    if total == 11:
        d = up <= 10
    elif total == 10:
        d = up <= 9
    elif total == 9:
        d = 3 <= up <= 6
    else:
        d = False
    return "double" if d and can_double else "hit"


class BasicStrategyPlayer(Player):
    """Flat minimum bet, the chart, never insurance. The no-counting ceiling."""

    kind = "basic"

    def decide(self, req) -> str:
        if req.kind == "bet":
            return min_bet_choice(req.legal)
        if req.kind == "insurance":
            return "no"
        return basic_play(req.hand.cards, VALUE[req.up[0]], req.legal)

    def explain(self, req, choice) -> dict:
        return {"rule": explain_play(req, choice, "always the minimum bet", "never takes insurance")}


def explain_play(req, choice, bet_reason, insurance_reason) -> str:
    if req.kind == "bet":
        return f"{bet_reason} -> {choice}"
    if req.kind == "insurance":
        return f"{insurance_reason} -> {choice}"
    total, soft = hand_value(req.hand.cards)
    cards = req.hand.cards
    pair = len(cards) == 2 and VALUE[cards[0][0]] == VALUE[cards[1][0]]
    what = f"pair of {cards[0][0]}s" if pair and choice == "split" else f"{'soft' if soft else 'hard'} {total}"
    return f"{what} vs {req.up[0]} -> {choice}"
