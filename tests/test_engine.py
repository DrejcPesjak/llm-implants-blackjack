import asyncio
import json
import random

import pytest

from blackjack.cards import hand_value, is_natural
from blackjack.engine import Table, run_sync
from blackjack.players import BasicStrategyPlayer, RandomPlayer, ReferenceCounter
from blackjack.players.basic_strategy import basic_play
from blackjack.rules import Rules
from blackjack.session import Session


class Script:
    """Answers from a fixed list and records what it was asked."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.asked = []

    def decide(self, req):
        self.asked.append((req.kind, req.legal))
        return self.answers.pop(0)


def deal(stack, answers, rules=None, seats=(1,), **kw):
    """One round from a stacked shoe. Deal order for one seat: player, dealer up, player, hole, then draws."""
    t = Table(rules or R(), seats, stacked=stack, **kw)
    scripts = {n: Script(a) for n, a in zip(seats, answers if isinstance(answers[0], list) else [answers])}
    run_sync(t, scripts, 1)
    return t, scripts


def R(**kw):
    """Classic rules for the hand-built cases, independent of the project defaults."""
    return Rules(**{"decks": 6, "bet_ladder": (100, 200, 400, 800), "allow_sit_out": False, **kw})


START = R().starting_bankroll


def test_hand_values():
    assert hand_value(["As", "6d"]) == (17, True)
    assert hand_value(["As", "6d", "Th"]) == (17, False)
    assert hand_value(["As", "Ad"]) == (12, True)
    assert hand_value(["As", "Ad", "9c"]) == (21, True)
    assert hand_value(["Ts", "7d", "5c"]) == (22, False)
    assert is_natural(["As", "Kd"]) and not is_natural(["7s", "7d", "7c"])


def test_natural_pays_three_to_two_and_player_does_not_act():
    t, s = deal(["As", "9d", "Kh", "7c"], ["100"])
    assert t.seats[1].bankroll == START + 150
    assert [k for k, _ in s[1].asked] == ["bet"]
    assert len(t.dealer) == 2            # nobody left to beat: dealer does not draw


def test_split_aces_one_card_each_and_21_is_not_a_natural():
    t, s = deal(["As", "9d", "Ah", "Tc", "Kh", "Qh"], ["100", "split"])
    seat = t.seats[1]
    assert [h.cards for h in seat.hands] == [["As", "Kh"], ["Ah", "Qh"]]
    assert [h.outcome for h in seat.hands] == ["win", "win"]
    assert seat.bankroll == START + 200   # 1:1 each, not 3:2
    assert len(s[1].asked) == 2           # no further decisions on split aces


def test_no_second_split_and_double_after_split():
    # 8 8 vs 6, split, first hand gets another 8: may double but not split again
    t, s = deal(["8s", "6d", "8h", "Tc", "8d", "3c", "Td", "9s", "5h"], ["100", "split", "double", "stand"])
    plays = [legal for kind, legal in s[1].asked if kind == "play"]
    assert "split" in plays[0]
    assert "split" not in plays[1] and "double" in plays[1]
    seat = t.seats[1]
    assert seat.hands[0].cards == ["8s", "8d", "Td"] and seat.hands[0].bet == 200   # bust, doubled
    assert seat.hands[1].cards == ["8h", "3c"]
    # dealer 6 + T = 16, draws 9 -> bust; second hand wins 100, first lost 200
    assert seat.bankroll == START - 200 + 100


def test_no_double_after_split_when_rule_off():
    _, s = deal(["8s", "6d", "8h", "Tc", "3d", "3c", "Td", "9s"], ["100", "split", "stand", "stand"],
                rules=R(double_after_split=False))
    plays = [legal for kind, legal in s[1].asked if kind == "play"]
    assert "double" in plays[0] and "double" not in plays[1] and "double" not in plays[2]


def test_double_wins_double():
    t, _ = deal(["5h", "6c", "6s", "Th", "Td", "8c"], ["100", "double"])
    assert t.seats[1].hands[0].cards == ["5h", "6s", "Td"]
    assert t.seats[1].bankroll == START + 200


def test_cannot_double_or_split_without_money():
    _, s = deal(["8s", "6d", "8h", "Tc", "5c"], ["100", "stand"], rules=R(starting_bankroll=150))
    assert s[1].asked[1] == ("play", ("hit", "stand"))


def test_no_double_on_three_cards_and_bust_loses_even_if_dealer_would_bust():
    t, s = deal(["5h", "6c", "4s", "Th", "3d", "Td"], ["100", "hit", "hit"])
    assert s[1].asked[2] == ("play", ("hit", "stand"))
    assert t.seats[1].bankroll == START - 100
    assert len(t.dealer) == 2


def test_push_and_plain_loss():
    t, _ = deal(["Th", "9c", "9s", "Td"], ["100", "stand"])
    assert t.seats[1].bankroll == START
    t, _ = deal(["Th", "9c", "8s", "Td"], ["100", "stand"])
    assert t.seats[1].bankroll == START - 100


def test_insurance_against_dealer_blackjack():
    t, s = deal(["Th", "Ac", "9s", "Kd"], ["100", "yes"])
    assert t.seats[1].bankroll == START          # lost 100, insurance paid 100
    assert [k for k, _ in s[1].asked] == ["bet", "insurance"]
    t, _ = deal(["Th", "Ac", "9s", "Kd"], ["100", "no"])
    assert t.seats[1].bankroll == START - 100
    t, _ = deal(["Ah", "Ac", "Ks", "Kd"], ["100", "yes"])   # natural vs natural, insured ("even money")
    assert t.seats[1].bankroll == START + 100


def test_insurance_lost_then_hand_continues():
    t, s = deal(["Th", "Ac", "9s", "6d", "Td"], ["100", "yes", "stand"])
    # dealer A+6 = soft 17 stands; player 19 wins 100, insurance lost 50
    assert t.seats[1].bankroll == START + 100 - 50
    assert len(t.dealer) == 2


def test_dealer_ten_up_blackjack_ends_round_without_insurance():
    t, s = deal(["Th", "Kc", "9s", "Ad"], ["100"])
    assert t.seats[1].bankroll == START - 100
    assert [k for k, _ in s[1].asked] == ["bet"]


def test_dealer_soft_17_rule():
    t, _ = deal(["Th", "Ac", "8s", "6d", "5c"], ["100", "no", "stand"])
    assert len(t.dealer) == 2 and t.seats[1].bankroll == START + 100
    t, _ = deal(["Th", "Ac", "8s", "6d", "4c"], ["100", "no", "stand"], rules=R(dealer_hits_soft_17=True))
    assert t.dealer == ["Ac", "6d", "4c"] and t.seats[1].bankroll == START - 100


def test_bets_offered_follow_bankroll_and_sit_out():
    _, s = deal(["Th", "9c", "9s", "Td"], ["100", "stand"], rules=R(starting_bankroll=250))
    assert s[1].asked[0] == ("bet", ("100", "200"))
    t, s = deal(["2h", "3c", "4s", "5d", "6c", "7c"], ["0"], rules=R(allow_sit_out=True))
    assert s[1].asked[0][1][0] == "0" and t.seats[1].bankroll == START and t.seats[1].rounds == 0
    with pytest.raises(ValueError):
        deal(["Th", "9c", "9s", "Td"], ["150"])


def test_two_seats_deal_order_and_batched_first_play():
    stack = ["5h", "9d", "6c", "6s", "8h", "Tc", "Td", "2c"]   # s1: 5 6   s2: 9 8   dealer: 6 T
    t = Table(R(), (1, 2), stacked=stack, batch_first_play=(1, 2))
    batches = []

    class P:
        def __init__(self, a): self.a = list(a)
        def decide(self, req): return self.a.pop(0)

    players = {1: P(["100", "double"]), 2: P(["100", "stand"])}
    gen = t.play_round()
    reqs = next(gen)
    try:
        while True:
            batches.append([(r.seat, r.kind) for r in reqs])
            reqs = gen.send([players[r.seat].decide(r) for r in reqs])
    except StopIteration:
        pass
    assert batches == [[(1, "bet"), (2, "bet")], [(1, "play"), (2, "play")]]
    assert t.seats[1].hands[0].cards == ["5h", "6s", "Td"] and t.seats[2].hands[0].cards == ["9d", "8h"]
    assert t.dealer == ["6c", "Tc", "2c"]         # 18: seat 1 (21, doubled) wins 200, seat 2 (17) loses 100
    assert (t.seats[1].bankroll, t.seats[2].bankroll) == (START + 200, START - 100)


def test_broke_seat_goes_out():
    t = Table(R(starting_bankroll=100), (1,), stacked=["Th", "9c", "8s", "Td", "2c", "2d", "2h", "2s"])
    assert run_sync(t, {1: Script(["100", "stand", "100"])}, 5) == 0 or t.seats[1].out
    assert t.seats[1].out and t.round == 1


def _session(seed, tmp=None, rounds=400):
    cfg = {"seed": seed, "rules": {"decks": 2, "penetration": 0.6, "allow_sit_out": False},
           "seat": [{"seat": 1, "kind": "basic"}, {"seat": 2, "kind": "random"}, {"seat": 3, "kind": "counter"}]}
    s = Session(cfg, log_dir=tmp)
    asyncio.run(s.run(rounds))
    return s


def test_same_seed_same_log_and_jsonl_roundtrip(tmp_path):
    a, b, c = _session(7, tmp_path), _session(7), _session(8)
    assert a.events == b.events
    assert a.events != c.events
    lines = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert lines == a.events
    assert [e["i"] for e in lines] == list(range(len(lines)))


def test_shuffle_only_between_rounds_and_money_is_conserved():
    s = _session(3, rounds=3000)
    net = {}
    last = None
    for e in s.events:
        if e["t"] == "shuffle" and not e["mid_round"]:
            assert last in (None, "session_start", "round_end", "seat_out"), last
        if e["t"] == "payout":
            net[e["seat"]] = net.get(e["seat"], 0) + e["delta"]
        last = e["t"]
    for n, seat in s.table.seats.items():
        assert seat.bankroll - s.rules.starting_bankroll == net.get(n, 0) == seat.sum_net
        assert seat.bankroll >= 0


def test_reference_counter_count_matches_ground_truth():
    rules = R(decks=6, starting_bankroll=10**9)
    t = Table(rules, (1, 2), seed=5)
    counter = ReferenceCounter(1)
    counter.attach(t)
    checks = []

    class Checked:
        def decide(self, req):
            checks.append(counter.running == t.running and abs(counter.true_count - t.true_count) < 1e-9)
            return counter.decide(req)

    run_sync(t, {1: Checked(), 2: BasicStrategyPlayer(2)}, 2000)
    assert len(checks) > 4000 and all(checks)


def test_counter_bets_follow_the_count():
    c = ReferenceCounter(1, sit_out=True)
    c.total = 312

    class Req:
        kind = "bet"
        legal = ("0", "100", "200", "400", "800")

    for running, seen, want in [(0, 0, "100"), (6, 0, "100"), (12, 0, "200"), (18, 0, "400"), (30, 0, "800"), (-8, 0, "0"), (6, 156, "200")]:
        c.running, c.seen = running, seen
        assert c.decide(Req) == want, (running, seen)


@pytest.mark.parametrize("cards,up,legal,want", [
    (["Th", "6c"], 10, "hs", "hit"), (["Th", "6c"], 6, "hs", "stand"), (["Th", "2c"], 3, "hs", "hit"),
    (["Th", "2c"], 4, "hs", "stand"), (["6h", "5c"], 10, "hsd", "double"), (["6h", "5c"], 11, "hsd", "hit"),
    (["6h", "4c"], 10, "hsd", "hit"), (["6h", "4c"], 9, "hsd", "double"), (["6h", "3c"], 2, "hsd", "hit"),
    (["6h", "3c"], 3, "hsd", "double"), (["6h", "3c", "2d"], 6, "hs", "hit"),
    (["Ah", "7c"], 2, "hsd", "stand"), (["Ah", "7c"], 3, "hsd", "double"), (["Ah", "7c"], 9, "hsd", "hit"),
    (["Ah", "2c", "5d"], 5, "hs", "stand"), (["Ah", "6c"], 2, "hsd", "hit"), (["Ah", "2c"], 5, "hsd", "double"),
    (["Ah", "8c"], 6, "hsd", "stand"),
    (["8h", "8c"], 10, "hsdp", "split"), (["Ah", "Ac"], 11, "hsdp", "split"), (["Th", "Kc"], 6, "hsdp", "stand"),
    (["9h", "9c"], 7, "hsdp", "stand"), (["9h", "9c"], 9, "hsdp", "split"), (["5h", "5c"], 6, "hsdp", "double"),
    (["4h", "4c"], 5, "hsdp", "split"), (["4h", "4c"], 4, "hsdp", "hit"), (["2h", "2c"], 8, "hsdp", "hit"),
    (["6h", "6c"], 6, "hsdp", "split"), (["7h", "7c"], 8, "hsdp", "hit"), (["8h", "8c"], 10, "hs", "hit"),
])
def test_basic_strategy_chart(cards, up, legal, want):
    names = {"h": "hit", "s": "stand", "d": "double", "p": "split"}
    assert basic_play(cards, up, tuple(names[c] for c in legal)) == want


def test_random_player_only_makes_legal_moves():
    t = Table(R(starting_bankroll=10**9), (1,), seed=2)
    run_sync(t, {1: RandomPlayer(1, rng=random.Random(1))}, 5000)   # the engine raises on an illegal choice
    assert t.seats[1].rounds == 5000
