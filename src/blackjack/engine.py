"""The blackjack table.

`Table.play_round()` is a generator and the single implementation of the rules.
It yields a list of `Request`s that can all be answered from the same table
snapshot, and expects a list of choices (strings) sent back in the same order.
A synchronous driver (simulations) and an asynchronous one (live sessions)
both drive this same generator.
"""

from __future__ import annotations

import random

from .cards import DECK, HILO, VALUE, hand_value, is_natural
from .rules import Rules


class Hand:
    __slots__ = ("cards", "bet", "done", "from_split", "doubled", "outcome", "delta")

    def __init__(self, bet: int, cards=None, from_split=False):
        self.cards = cards or []
        self.bet = bet
        self.done = False
        self.from_split = from_split
        self.doubled = False
        self.outcome = None     # win / lose / push / blackjack
        self.delta = 0          # net result of the hand


class Seat:
    __slots__ = ("n", "bankroll", "hands", "insurance", "splits", "out",
                 "rounds", "sum_bet", "sum_wagered", "sum_net", "sum_net2", "_start")

    def __init__(self, n: int, bankroll: int):
        self.n = n
        self.bankroll = bankroll
        self.hands: list[Hand] = []
        self.insurance = 0
        self.splits = 0
        self.out = False
        # running statistics over rounds in which the seat placed a bet
        self.rounds = 0
        self.sum_bet = 0        # initial bets only
        self.sum_wagered = 0    # including doubles, splits, insurance
        self.sum_net = 0
        self.sum_net2 = 0
        self._start = bankroll

    @property
    def edge(self) -> float:
        """Net result per unit of initial bet."""
        return self.sum_net / self.sum_bet if self.sum_bet else 0.0

    @property
    def edge_se(self) -> float:
        n = self.rounds
        if n < 2 or not self.sum_bet:
            return 0.0
        var = max(0.0, self.sum_net2 / n - (self.sum_net / n) ** 2)
        return (n * var) ** 0.5 / self.sum_bet


class Request:
    """One decision asked of one seat."""

    __slots__ = ("seat", "kind", "legal", "hand", "hand_index", "up", "table")

    def __init__(self, seat, kind, legal, table, hand=None, hand_index=0, up=None):
        self.seat = seat            # seat number
        self.kind = kind            # "bet" | "play" | "insurance"
        self.legal = legal          # tuple of legal choices (strings)
        self.table = table          # live Table, for players that need the full picture
        self.hand = hand            # the Hand being played (kind == "play")
        self.hand_index = hand_index
        self.up = up                # dealer upcard (card string) once dealt


class Table:
    def __init__(self, rules: Rules, seats, seed: int = 0, emit=None,
                 stacked=None, batch_first_play=()):
        """
        seats: iterable of seat numbers.
        emit: optional callable(event_dict); when None no event objects are built.
        stacked: optional list of cards dealt in exactly this order (tests).
        batch_first_play: seat numbers whose first play of the round is asked
            together, from the table as it stands right after the deal.
        """
        self.rules = rules
        self.seats = {n: Seat(n, rules.starting_bankroll) for n in seats}
        self.rng = random.Random(seed)
        self.emit = emit
        self.batch_first_play = frozenset(batch_first_play)
        self.card_watchers = []      # callables(rank) for every card that becomes visible
        self.shuffle_watchers = []   # callables() on every shuffle
        self.total_cards = 52 * rules.decks
        self.round = 0
        self.dealer: list[str] = []
        self.hole_hidden = False
        self.running = 0             # Hi-Lo running count of visible cards (ground truth)
        self.seen = 0
        self._stacked = list(stacked) if stacked is not None else None
        self._shoe: list[str] = []
        self._dealt = 0
        self._fresh = False
        self._load()

    # ---------- shoe ----------
    def _load(self):
        if self._stacked is not None:
            self._shoe = self._stacked[::-1]
            self.total_cards = max(len(self._shoe), 1)
        else:
            self._shoe = list(DECK) * self.rules.decks
            self.rng.shuffle(self._shoe)
        self._dealt = 0
        self.running = 0
        self.seen = 0
        self._fresh = True

    def _shuffle(self, mid_round=False):
        self._load()
        for w in self.shuffle_watchers:
            w()
        if self.emit:
            self.emit({"t": "shuffle", "round": self.round, "shoe_size": len(self._shoe), "mid_round": mid_round})

    def needs_shuffle(self) -> bool:
        if self._stacked is not None:
            return False
        return self._dealt >= self.rules.penetration * self.total_cards

    def _draw(self, visible=True) -> str:
        if not self._shoe:
            # the shoe ran dry inside a round (tiny shoes dealt very deep): fresh shoe
            if self._stacked is not None:
                raise RuntimeError("stacked shoe ran out of cards")
            self._shuffle(mid_round=True)
        c = self._shoe.pop()
        self._dealt += 1
        if visible:
            self._see(c)
        return c

    def _see(self, c: str):
        r = c[0]
        self.running += HILO[r]
        self.seen += 1
        for w in self.card_watchers:
            w(r)

    @property
    def cards_left(self) -> int:
        return len(self._shoe)

    @property
    def true_count(self) -> float:
        unseen = self.total_cards - self.seen
        return self.running / (unseen / 52) if unseen > 0 else 0.0

    # ---------- the round ----------
    def play_round(self):
        R = self.rules
        emit = self.emit
        if self.needs_shuffle():
            self._shuffle()
        elif self._fresh and emit and self.round == 0:
            emit({"t": "shuffle", "round": 0, "shoe_size": len(self._shoe), "mid_round": False})
        self._fresh = False

        active = [s for s in self.seats.values() if not s.out]
        if not active:
            return
        self.round += 1
        rnd = self.round
        self.dealer = []
        self.hole_hidden = False
        for s in active:
            s.hands = []
            s.insurance = 0
            s.splits = 0
            s._start = s.bankroll
        if emit:
            emit({"t": "round_start", "round": rnd, "bankrolls": {str(s.n): s.bankroll for s in self.seats.values()}})

        # --- bets: everyone at once
        reqs = []
        for s in active:
            legal = tuple(str(b) for b in R.bet_ladder if b <= s.bankroll)
            if R.allow_sit_out:
                legal = ("0",) + legal
            reqs.append(Request(s.n, "bet", legal, self))
        choices = yield reqs
        tc, rc = self.true_count, self.running
        playing = []
        for s, req, ch in zip(active, reqs, choices):
            if ch not in req.legal:
                raise ValueError(f"seat {s.n}: illegal bet {ch!r}, legal {req.legal}")
            bet = int(ch)
            if bet:
                s.bankroll -= bet
                s.hands = [Hand(bet)]
                s.sum_bet += bet
                s.sum_wagered += bet
                playing.append(s)
            if emit:
                emit({"t": "bet", "round": rnd, "seat": s.n, "amount": bet,
                      "hidden": {"true_count": round(tc, 3), "running_count": rc}})

        if not playing:
            # everyone sat out: the shoe still moves on, as if strangers played the round
            burned = [self._draw() for _ in range(min(6, len(self._shoe)))]
            if emit:
                emit({"t": "burn", "round": rnd, "cards": burned})
            self._end_round(rnd, active)
            return

        # --- deal
        for i in range(2):
            for s in playing:
                c = self._draw()
                s.hands[0].cards.append(c)
                if emit:
                    emit({"t": "deal", "round": rnd, "to": s.n, "hand": 0, "card": c, "face_up": True})
            c = self._draw(visible=(i == 0))
            self.dealer.append(c)
            if emit:
                emit({"t": "deal", "round": rnd, "to": "dealer", "hand": 0,
                      "card": c if i == 0 else None, "face_up": i == 0})
        self.hole_hidden = True
        up = self.dealer[0]
        upv = VALUE[up[0]]

        # --- insurance
        if R.insurance and upv == 11:
            ins = [s for s in playing if s.bankroll >= s.hands[0].bet // 2]
            if ins:
                reqs = [Request(s.n, "insurance", ("yes", "no"), self, hand=s.hands[0], up=up) for s in ins]
                choices = yield reqs
                for s, ch in zip(ins, choices):
                    if ch not in ("yes", "no"):
                        raise ValueError(f"seat {s.n}: illegal insurance answer {ch!r}")
                    if ch == "yes":
                        s.insurance = s.hands[0].bet // 2
                        s.bankroll -= s.insurance
                        s.sum_wagered += s.insurance
                    if emit:
                        emit({"t": "insurance", "round": rnd, "seat": s.n, "taken": ch == "yes",
                              "hidden": {"true_count": round(self.true_count, 3)}})

        # --- peek
        if upv >= 10:
            dealer_bj = is_natural(self.dealer)
            if emit:
                emit({"t": "peek", "round": rnd, "dealer_blackjack": dealer_bj})
            if dealer_bj:
                self._reveal(rnd)
                for s in playing:
                    if s.insurance:
                        s.bankroll += 3 * s.insurance
                        if emit:
                            emit({"t": "payout", "round": rnd, "seat": s.n, "hand": None,
                                  "delta": 2 * s.insurance, "outcome": "insurance"})
                    h = s.hands[0]
                    if is_natural(h.cards):
                        self._settle(rnd, s, 0, h, "push", 0)
                    else:
                        self._settle(rnd, s, 0, h, "lose", -h.bet)
                self._end_round(rnd, active)
                return
        for s in playing:
            if s.insurance and emit:
                emit({"t": "payout", "round": rnd, "seat": s.n, "hand": None,
                      "delta": -s.insurance, "outcome": "insurance_lost"})

        # --- naturals are paid at once
        for s in playing:
            h = s.hands[0]
            if is_natural(h.cards):
                if emit:
                    emit({"t": "hand_end", "round": rnd, "seat": s.n, "hand": 0, "reason": "blackjack", "total": 21})
                self._settle(rnd, s, 0, h, "blackjack", int(h.bet * R.blackjack_payout))

        # --- optional: batched seats decide their first play from this snapshot
        pre = {}
        if self.batch_first_play:
            group = [s for s in playing if s.n in self.batch_first_play and not s.hands[0].done]
            if len(group) > 1:
                reqs = [Request(s.n, "play", self._legal_plays(s, s.hands[0]), self, hand=s.hands[0], up=up) for s in group]
                choices = yield reqs
                pre = {s.n: ch for s, ch in zip(group, choices)}

        # --- player turns
        for s in playing:
            i = 0
            while i < len(s.hands):
                h = s.hands[i]
                while not h.done:
                    total, _ = hand_value(h.cards)
                    if total >= 21:
                        h.done = True
                        if emit:
                            emit({"t": "hand_end", "round": rnd, "seat": s.n, "hand": i,
                                  "reason": "bust" if total > 21 else "21", "total": total})
                        break
                    legal = self._legal_plays(s, h)
                    if s.n in pre:
                        ch = pre.pop(s.n)
                    else:
                        ch = (yield [Request(s.n, "play", legal, self, hand=h, hand_index=i, up=up)])[0]
                    if ch not in legal:
                        raise ValueError(f"seat {s.n}: illegal play {ch!r}, legal {legal}")
                    if emit:
                        emit({"t": "decision", "round": rnd, "seat": s.n, "hand": i, "kind": "play",
                              "legal": list(legal), "choice": ch, "cards": list(h.cards), "total": total, "up": up})
                    if ch == "hit":
                        self._deal_to(rnd, s, i, h)
                    elif ch == "stand":
                        h.done = True
                        if emit:
                            emit({"t": "hand_end", "round": rnd, "seat": s.n, "hand": i,
                                  "reason": "stand", "total": total})
                    elif ch == "double":
                        s.bankroll -= h.bet
                        s.sum_wagered += h.bet
                        h.bet *= 2
                        h.doubled = True
                        self._deal_to(rnd, s, i, h)
                        h.done = True
                        if emit:
                            emit({"t": "hand_end", "round": rnd, "seat": s.n, "hand": i,
                                  "reason": "double", "total": hand_value(h.cards)[0]})
                    else:  # split
                        s.splits += 1
                        s.bankroll -= h.bet
                        s.sum_wagered += h.bet
                        a = Hand(h.bet, [h.cards[0]], from_split=True)
                        b = Hand(h.bet, [h.cards[1]], from_split=True)
                        s.hands[i:i + 1] = [a, b]
                        aces = VALUE[h.cards[0][0]] == 11
                        for j, nh in ((i, a), (i + 1, b)):
                            self._deal_to(rnd, s, j, nh)
                            if aces and R.split_aces_one_card:
                                nh.done = True
                                if emit:
                                    emit({"t": "hand_end", "round": rnd, "seat": s.n, "hand": j,
                                          "reason": "split_aces", "total": hand_value(nh.cards)[0]})
                        h = s.hands[i]
                i += 1

        # --- dealer
        self._reveal(rnd)
        live = any(h.outcome is None and hand_value(h.cards)[0] <= 21 for s in playing for h in s.hands)
        if live:
            while True:
                total, soft = hand_value(self.dealer)
                if total > 17 or (total == 17 and not (soft and R.dealer_hits_soft_17)):
                    break
                c = self._draw()
                self.dealer.append(c)
                if emit:
                    emit({"t": "deal", "round": rnd, "to": "dealer", "hand": 0, "card": c, "face_up": True})
        dtotal, _ = hand_value(self.dealer)
        if emit:
            emit({"t": "hand_end", "round": rnd, "seat": "dealer", "hand": 0,
                  "reason": "bust" if dtotal > 21 else "stand", "total": dtotal})

        # --- settle
        for s in playing:
            for i, h in enumerate(s.hands):
                if h.outcome is not None:
                    continue
                total, _ = hand_value(h.cards)
                if total > 21:
                    self._settle(rnd, s, i, h, "lose", -h.bet)
                elif dtotal > 21 or total > dtotal:
                    self._settle(rnd, s, i, h, "win", h.bet)
                elif total == dtotal:
                    self._settle(rnd, s, i, h, "push", 0)
                else:
                    self._settle(rnd, s, i, h, "lose", -h.bet)
        self._end_round(rnd, active)

    # ---------- helpers ----------
    def _legal_plays(self, s: Seat, h: Hand) -> tuple:
        R = self.rules
        legal = ["hit", "stand"]
        if len(h.cards) == 2 and s.bankroll >= h.bet:
            if not h.from_split or R.double_after_split:
                legal.append("double")
            if VALUE[h.cards[0][0]] == VALUE[h.cards[1][0]] and s.splits < R.max_splits:
                legal.append("split")
        return tuple(legal)

    def _deal_to(self, rnd, s: Seat, i: int, h: Hand):
        c = self._draw()
        h.cards.append(c)
        if self.emit:
            self.emit({"t": "deal", "round": rnd, "to": s.n, "hand": i, "card": c, "face_up": True})

    def _reveal(self, rnd):
        if self.hole_hidden:
            self.hole_hidden = False
            self._see(self.dealer[1])
            if self.emit:
                self.emit({"t": "reveal", "round": rnd, "card": self.dealer[1]})

    def _settle(self, rnd, s: Seat, i: int, h: Hand, outcome: str, delta: int):
        h.outcome = outcome
        h.delta = delta
        h.done = True
        s.bankroll += h.bet + delta
        if self.emit:
            self.emit({"t": "payout", "round": rnd, "seat": s.n, "hand": i, "delta": delta, "outcome": outcome})

    def _end_round(self, rnd, active):
        min_bet = self.rules.min_bet
        for s in active:
            if s.hands:
                net = s.bankroll - s._start
                s.rounds += 1
                s.sum_net += net
                s.sum_net2 += net * net
        if self.emit:
            self.emit({"t": "round_end", "round": rnd,
                       "bankrolls": {str(s.n): s.bankroll for s in self.seats.values()},
                       "running_count": self.running, "true_count": round(self.true_count, 3),
                       "cards_left": len(self._shoe)})
        for s in active:
            if s.bankroll < min_bet:
                s.out = True
                if self.emit:
                    self.emit({"t": "seat_out", "round": rnd, "seat": s.n})


def run_sync(table: Table, players: dict, rounds: int) -> int:
    """Drive a table with players that answer immediately. Returns rounds played."""
    decide = {n: p.decide for n, p in players.items()}
    played = 0
    for _ in range(rounds):
        gen = table.play_round()
        try:
            reqs = next(gen)
            while True:
                reqs = gen.send([decide[r.seat](r) for r in reqs])
        except StopIteration:
            pass
        if all(s.out for s in table.seats.values()):
            break
        played += 1
    return played
