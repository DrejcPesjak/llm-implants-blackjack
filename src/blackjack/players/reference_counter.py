"""A scripted perfect Hi-Lo counter: the measuring stick for what counting is worth."""

from math import floor

from ..cards import HILO, VALUE, hand_value
from .base import Player
from .basic_strategy import basic_play


class ReferenceCounter(Player):
    kind = "counter"

    def __init__(self, seat, rng=None, ladder=None, sit_out=False, deviations=False, **kw):
        super().__init__(seat, rng)
        self.ladder = tuple(ladder) if ladder else None   # None = the table's ladder
        self.sit_out = sit_out
        self.deviations = deviations
        self.running = 0
        self.seen = 0
        self.total = 52

    def attach(self, table):
        self.total = table.total_cards
        table.card_watchers.append(self._see)
        table.shuffle_watchers.append(self._reset)

    def _see(self, rank):
        self.running += HILO[rank]
        self.seen += 1

    def _reset(self):
        self.running = 0
        self.seen = 0

    @property
    def true_count(self) -> float:
        unseen = self.total - self.seen
        return self.running / (unseen / 52) if unseen > 0 else 0.0

    def decide(self, req) -> str:
        tc = self.true_count
        if req.kind == "bet":
            ladder = [b for b in (self.ladder or [int(x) for x in req.legal]) if b and str(b) in req.legal]
            if self.sit_out and tc <= -1 and "0" in req.legal:
                return "0"
            if not ladder:
                return req.legal[0]
            return str(ladder[max(0, min(len(ladder) - 1, floor(tc) - 1))])
        if req.kind == "insurance":
            return "yes" if tc >= 3 else "no"
        cards, legal = req.hand.cards, req.legal
        up = VALUE[req.up[0]]
        choice = basic_play(cards, up, legal)
        if not self.deviations or choice == "split":
            return choice
        total, soft = hand_value(cards)
        if soft:
            return choice
        can_double = "double" in legal
        if total == 16 and up == 10:
            return "stand" if tc >= 0 else "hit"
        if total == 15 and up == 10:
            return "stand" if tc >= 4 else "hit"
        if total == 12:
            if up == 2:
                return "stand" if tc >= 3 else "hit"
            if up == 3:
                return "stand" if tc >= 2 else "hit"
            if up == 4:
                return "stand" if tc >= 0 else "hit"
        if total == 13 and up == 2:
            return "stand" if tc >= -1 else "hit"
        if can_double:
            if total == 11 and up == 11 and tc >= 1:
                return "double"
            if total == 10 and up >= 10 and tc >= 4:
                return "double"
            if total == 9 and ((up == 2 and tc >= 1) or (up == 7 and tc >= 3)):
                return "double"
        return choice

    def explain(self, req, choice) -> dict:
        from .basic_strategy import explain_play
        tc = f"true count {self.true_count:+.1f} (running {self.running:+d})"
        return {"rule": explain_play(req, choice, tc, tc), "true_count": round(self.true_count, 2), "running": self.running}
