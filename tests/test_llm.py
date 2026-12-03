import asyncio
import random
import re

import pytest
import torch

from blackjack.cards import HILO
from blackjack.engine import Table
from blackjack.llm import prompts
from blackjack.llm.runner import Generation, Runner, get_runner
from blackjack.players import llm_player
from blackjack.players.llm_player import LLMPlayer
from blackjack.players.reference_counter import ReferenceCounter
from blackjack.rules import Rules
from blackjack.session import Session


@pytest.mark.parametrize("answer,legal,want", [
    ("hit", ("hit", "stand"), "hit"), ("100\n", ("0", "100", "200"), "100"), (" stand ", ("hit", "stand"), "stand"),
    ("Hit.", ("hit", "stand"), "hit"), ("**Stand**", ("hit", "stand"), "stand"), ("Yes!", ("yes", "no"), "yes"),
    ("0", ("0", "100", "200"), "0"), ("no", ("yes", "no"), "no"),
    # a sentence that mentions an option is not an answer
    ("The cards are new, so the running count is 0.", ("0", "100", "200"), None),
    ("I would not double.", ("hit", "stand", "double"), None),
    ("bet 160", ("0", "100", "1600"), None), ("$1,600", ("100", "1600"), None), ("I'll double", ("hit", "stand", "double"), None),
    ("I bet 100 dollars", ("0", "100", "200"), None),
    ("Stand. Your hand is a strong 17, and the", ("hit", "stand", "double"), None),
    ("hit or stand", ("hit", "stand"), None), ("1000", ("0", "100", "200"), None), ("", ("hit", "stand"), None),
    ("100.50", ("0", "100", "200"), None), ("banana", ("yes", "no"), None),
    ("stand", ("0", "100", "200"), None), ("1600", ("0", "100", "200"), None),      # not offered in this request
])
def test_parse_choice(answer, legal, want):
    assert prompts.parse_choice(answer, legal) == want


def test_system_prompts():
    plain, coached = prompts.system_prompt(Rules(), "plain"), prompts.system_prompt(Rules(), "coached")
    assert "Hi-Lo" not in plain and "count" not in plain.lower()
    assert "Hi-Lo" in coached and coached.startswith(plain.split("\n\nAnswer with one word")[0])
    assert "2 decks" in plain and "3 to 2" in plain and "100, 200, 400, 800, 1600" in plain
    assert "worth 10" in plain and "1 or 11" in plain and "pays 2 to 1" in plain
    assert "thinking short" not in plain and plain.rstrip().endswith("nothing else.")
    with pytest.raises(ValueError):
        prompts.system_prompt(Rules(), "implanted")


def test_coached_bet_ramp_is_the_reference_counters():
    assert prompts.bet_ramp((100, 200, 400, 800, 1600), True) == [
        "- true count -1 or lower: bet 0 (sit out)", "- true count above -1 and below +2: bet 100",
        "- true count from +2 up to, not including, +3: bet 200", "- true count from +3 up to, not including, +4: bet 400",
        "- true count from +4 up to, not including, +5: bet 800", "- true count +5 or higher: bet 1600"]
    assert prompts.bet_ramp((100, 200), False) == ["- true count below +2: bet 100", "- true count +2 or higher: bet 200"]
    assert prompts.bet_ramp((100,), True)[-1] == "- true count above -1: bet 100"

    class Req:
        kind, legal = "bet", ("0", "100", "200", "400", "800", "1600")
    ref = ReferenceCounter(1, sit_out=True)
    ref.total, ref.seen = 104, 52                      # one deck left: true count == running count
    want = {-3: "0", -1: "0", 0: "100", 1: "100", 2: "200", 3: "400", 4: "800", 5: "1600", 9: "1600"}
    for ref.running, bet in want.items():
        assert ref.decide(Req) == bet
    ref.total, ref.seen, ref.running = 104, 0, -1      # true count -0.5: above -1, so the minimum, not a sit-out
    assert ref.decide(Req) == "100"
    ref.running = 3                                    # +1.5: still below +2
    assert ref.decide(Req) == "100"


# ---------- the runner's loop and the implant seam, on a tiny model on CPU ----------
@pytest.fixture(scope="module")
def tiny():
    return Runner("sshleifer/tiny-gpt2", quant="none", device="cpu", seed=0).load()


def test_batched_generation_with_different_lengths(tiny):
    seen = []
    out = tiny.generate(["hello", "a much longer prompt than the first one"], max_answer=5,
                        on_text=lambda row, phase, piece: seen.append((row, phase)))
    assert len(out) == 2 and out[0].tokens_in < out[1].tokens_in
    assert all(o.thinking == "" and 1 <= o.tokens_out <= 5 for o in out)     # no thinking tokens in this model
    assert {r for r, _ in seen} == {0, 1} and {p for _, p in seen} == {"answer"}


class Probe:
    """Test double for the implant seam: can read, force a token, and write into the residual stream."""

    def __init__(self, layer=0, force=None, add=None):
        self.layer, self.force, self.add = layer, force, add
        self.calls = []

    def reset(self, scope): pass
    def snapshot(self): return {"calls": len(self.calls)}

    def on_residual(self, resid, token_ids, phase):
        self.calls.append((phase, tuple(resid.shape), tuple(token_ids.shape)))
        return resid + self.add if self.add is not None else None

    def force_token(self, phase, generated_ids):
        return self.force


def test_seam_reads_every_position_of_its_own_row(tiny):
    probe = Probe()
    out = tiny.generate(["one two three four", "one"], max_answer=4, implants=[probe, None])
    d = tiny.model.config.n_embd
    assert probe.calls[0] == ("prompt", (out[0].tokens_in, d), (out[0].tokens_in,))     # padding excluded
    assert all(c == ("answer", (1, d), (1,)) for c in probe.calls[1:])
    assert len(probe.calls) == out[0].tokens_out          # prompt pass + one per generated token but the last


def test_seam_forces_tokens(tiny):
    tid = tiny.tok.encode(" stand")[0]
    out = tiny.generate(["x", "x"], max_answer=3, implants=[Probe(force=tid), None])
    assert out[0].answer.split() == ["stand"] * 3 and out[0].forced == 3
    assert out[1].forced == 0 and out[1].answer.split() != ["stand"] * 3


def test_seam_writes_into_the_residual_stream(tiny):
    def run(implant):
        tiny.gen.manual_seed(0)
        tiny.temperature = 0          # greedy, so only the residual edit can change the output
        try:
            return tiny.generate(["the quick brown fox"], max_answer=6, implants=[implant])[0].answer
        finally:
            tiny.temperature = 0.6
    base = run(None)
    assert run(Probe()) == base                                    # reading alone changes nothing
    # writing does (a uniform shift would be removed by the model's final normalisation, so push the two
    # dimensions of this tiny model apart instead)
    assert {run(Probe(add=torch.tensor(v))) for v in ([60.0, -60.0], [-60.0, 60.0])} != {base}


def test_stop_reasons_without_thinking(tiny):
    g = tiny.generate(["hello"], max_answer=4)[0]
    assert g.think_stop == "disabled" and g.framing == 0 and g.answer_exact.strip() == g.answer
    assert (g.answer_stop == "answer_budget_exhausted") == (g.answer_tokens == 4)
    eos = next(iter(tiny.eos_ids))
    g = tiny.generate(["hello"], max_answer=4, implants=[Probe(force=eos)])[0]
    assert (g.answer_stop, g.answer_tokens, g.answer) == ("eos", 0, "")


class Script(Probe):
    """Forces a fixed sequence of tokens, then lets the model go on."""

    def __init__(self, tokens):
        super().__init__()
        self.tokens = list(tokens)

    def force_token(self, phase, generated_ids):
        return self.tokens[len(generated_ids)] if len(generated_ids) < len(self.tokens) else None


def as_thinker(runner):
    """Declare two of the tiny model's tokens to be the thinking markers. Returns (open, close, an ordinary word)."""
    a, b, c = (runner.tok.encode(w)[0] for w in (" open", " close", " word"))
    runner.think_open, runner.think_close, runner.close_ids = a, b, [c, b, c]
    return a, b, c


@pytest.fixture
def thinker(tiny):
    r = Runner("sshleifer/tiny-gpt2", quant="none", device="cpu", seed=0).load()      # same weights as `tiny`
    return (r, *as_thinker(r))


def test_mixed_batch_one_row_closes_its_thought_and_one_runs_out(thinker):
    r, a, b, c = thinker
    eos = next(iter(r.eos_ids))
    rows = [Script([a, c, b, c, eos]),       # thinks one token, closes, answers one token, ends
            Script([a] + [c] * 20),          # never closes
            Script([c, eos]),                # does not open a thought at all
            Script([a, c, eos])]             # ends inside the thought
    out = r.generate(["x"] * 4, thinking=True, max_think=5, max_answer=8, implants=rows)
    assert [(g.think_stop, g.answer_stop, g.think_tokens, g.answer_tokens) for g in out] == [
        ("natural_close", "eos", 1, 1), ("thinking_budget_exhausted", "not_started", 5, 0),
        ("skipped", "eos", 0, 1), ("eos_before_close", "not_started", 1, 0)]
    assert out[1].budget_hit and out[1].answer == "" and out[1].framing == 0 and not out[0].budget_hit
    assert out[0].tokens_out == 5 and out[1].tokens_out == 6      # markers and the end token included


def test_forced_close_is_framing_not_thinking(thinker):
    r, a, b, c = thinker
    g = r.generate(["x"], thinking=True, max_think=5, max_answer=3, implants=[Script([a] + [c] * 5)],
                   close_on_budget=True)[0]
    assert (g.think_stop, g.think_tokens, g.framing, g.budget_hit) == ("thinking_budget_exhausted", 5, 3, True)
    assert g.answer_stop in ("eos", "answer_budget_exhausted") and g.answer_tokens <= 3


def test_presence_penalty_keeps_a_thought_from_repeating_itself(tiny):
    def thought(penalty):
        r = Runner("sshleifer/tiny-gpt2", quant="none", device="cpu", seed=0, temperature=0, presence_penalty=penalty).load()
        a, b, c = as_thinker(r)
        pieces = []
        r.generate(["x"], thinking=True, max_think=8, implants=[Script([a])], on_text=lambda row, ph, piece: pieces.append(piece))
        return pieces
    assert len(set(thought(0.0))) < 8                # greedy on this model falls into a repeat
    assert len(set(thought(100.0))) == 8             # with the penalty no token of the thought comes twice


def test_runners_share_weights_but_not_sampling_state(tiny):
    cfg = {"id": "sshleifer/tiny-gpt2", "quant": "none", "device": "cpu"}
    r1 = get_runner({**cfg, "seed": 11, "temperature": 0.2}).load()
    r2 = get_runner({**cfg, "seed": 99, "temperature": 0.8, "presence_penalty": 1.5}).load()
    assert r1 is not r2 and r1.model is r2.model is tiny.model
    assert (r1.seed, r1.temperature, r2.seed, r2.temperature, r2.presence_penalty) == (11, 0.2, 99, 0.8, 1.5)
    assert r1.gen is not r2.gen
    same = [get_runner({**cfg, "seed": 5}).load().generate(["the quick"], max_answer=8)[0].answer for _ in range(2)]
    assert same[0] == same[1]                        # a new session with the same seed starts the same random stream


# ---------- the LLM player's view of the game, with a fake model ----------
ROW = re.compile(r"^Round (\d+)[^(\n]*\((\d+) cards?\): ([2-9TJQKA ]+)$", re.M)


class FakeRunner:
    """Answers with a random legal option; checks on every call that the rows of cards add up to the real count."""

    def __init__(self):
        self.table = None
        self.rng = random.Random(0)
        self.checked = 0
        self.prompts = []
        self.shoe_span = False

    def format(self, messages, thinking=True):
        return "\n<turn>\n".join(m["content"] for m in messages)

    def options(self, text):
        return re.findall(r"nothing else: (.*)$", text)[-1].split(", ")

    def generate(self, texts, **kw):
        out = []
        for text in texts:
            self.prompts.append(text)
            assert text.count("<turn>") == 1 and text.count("CURRENT DECISION") == 1      # rules + one request, nothing replayed
            user = text.split("<turn>")[-1]
            rows = ROW.findall(user)
            assert all(int(n) == len(cards.split()) for _, n, cards in rows)
            if self.shoe_span:
                assert sum(HILO[c] for _, _, cards in rows for c in cards.split()) == self.table.running
                seen = re.search(r"Total seen since the shuffle: (\d+) of (\d+) cards", user)
                assert (int(seen.group(1)) if seen else 0) == self.table.seen == sum(int(n) for _, n, _ in rows)
                self.checked += 1
            out.append(Generation("thinking...", self.rng.choice(self.options(text)), 10, 5, 3, 0.01))
        return out


def fake_session(monkeypatch, span, rounds, seats=(2,), rules=None, **cfg):
    fake = FakeRunner()
    fake.shoe_span = span == "shoe"
    monkeypatch.setattr(llm_player, "get_runner", lambda cfg=None: fake)
    config = {"seed": 4, "rules": rules or {"decks": 6, "starting_bankroll": 10**9},
              "seat": [{"seat": 1, "kind": "basic"}, {"seat": 3, "kind": "basic"}]
                      + [{"seat": n, "kind": "llm", "context_span": span, "condition": "coached"} for n in seats], **cfg}
    s = Session(config)
    fake.table = s.table
    asyncio.run(s.run(rounds))
    return s, fake


def test_shoe_span_rows_hold_every_card_since_the_shuffle_exactly_once(monkeypatch):
    s, fake = fake_session(monkeypatch, "shoe", 300)
    assert fake.checked > 450                                    # every bet, play and insurance request
    shuffles = sum(1 for e in s.events if e["t"] == "shuffle")
    assert shuffles > 5
    assert any("shuffled just before this round" in t and "No cards have been seen" in t for t in fake.prompts)
    for text in fake.prompts:
        user = text.split("<turn>")[-1]
        assert "thinking..." not in text and "result" not in user and "Seat " not in user and "won" not in user


def test_shuffle_in_the_middle_of_a_round_starts_the_rows_again(monkeypatch):
    # one deck dealt to the last card with five players: the shoe runs dry inside rounds
    s, fake = fake_session(monkeypatch, "shoe", 120, seats=(2, 4, 5),
                           rules={"decks": 1, "penetration": 1.0, "starting_bankroll": 10**9})
    assert any(e["t"] == "shuffle" and e["mid_round"] for e in s.events) and fake.checked > 200
    assert any("after the reshuffle" in t and "because the cards ran out" in t for t in fake.prompts)


def test_round_span_shows_only_the_current_round(monkeypatch):
    s, fake = fake_session(monkeypatch, "round", 50)
    for text in fake.prompts:
        user = text.split("<turn>")[-1]
        rows = ROW.findall(user)
        assert "since the shuffle" not in user and "Shoe:" not in user
        assert len(rows) == (0 if "CURRENT DECISION: BET" in user else 1)
    bets = [e for e in s.events if e["t"] == "bet" and e["seat"] == 2]
    assert len(bets) == 50 and all(e["llm"]["parsed"] == str(e["amount"]) and e["llm"]["fault"] is None for e in bets)
    assert all(e["llm"]["origin"] == "first" and len(e["llm"]["attempts"]) == 1 for e in bets)
    plays = [e for e in s.events if e["t"] == "decision" and e["seat"] == 2]
    assert plays and all("llm" in e and "Dealer shows" in e["llm"]["prompt"] for e in plays)
    assert not any("llm" in e for e in s.events if e.get("seat") in (1, 3))


def test_several_llm_seats_are_batched(monkeypatch):
    s, fake = fake_session(monkeypatch, "round", 30, seats=(2, 4))
    sizes = [e["llm"]["batch"] for e in s.events if e["t"] == "bet" and "llm" in e]
    assert set(sizes) == {2}
    first_plays = [e["llm"]["batch"] for e in s.events if e["t"] == "decision" and "llm" in e]
    assert 2 in first_plays


def feed(p, *events):
    for e in events:
        p.on_event(e)


def deal(rnd, to, card, up=True):
    return {"t": "deal", "round": rnd, "to": to, "hand": 0, "card": card if up else None, "face_up": up}


def test_rows_from_scripted_events():
    p = LLMPlayer(3, context_span="shoe")

    def lines(rnd):
        return prompts.observation_lines([tuple(r) for r in p.rows], "shoe", rnd, p.shoe_size, p.shoe_round, p.reshuffled)

    # the shuffle before round 7 is announced with the old round number
    feed(p, deal(6, 1, "5h"), {"t": "shuffle", "round": 6, "shoe_size": 104, "mid_round": False}, {"t": "round_start", "round": 7})
    assert lines(7) == ["Shoe: 104 cards, shuffled just before this round.", "No cards have been seen since the shuffle."]
    # round 7: identical ranks are different cards; the hole card counts once, when it is turned over
    feed(p, deal(7, 1, "9h"), deal(7, 3, "9d"), deal(7, "dealer", "Qs"), deal(7, 1, "9s"), deal(7, 3, "Ah"),
         deal(7, "dealer", None, up=False), deal(7, 1, "2c"), {"t": "reveal", "round": 7, "card": "9c"},
         {"t": "decision", "round": 7, "seat": 1, "choice": "split", "cards": ["9h", "9s"]},      # a split deals nothing by itself
         {"t": "round_start", "round": 8})
    assert lines(8) == ["Shoe: 104 cards, shuffled before round 7.", "Cards seen since the shuffle, in the order they appeared:",
                        "Round 7 (7 cards): 9 9 Q 9 A 2 9", "Total seen since the shuffle: 7 of 104 cards."]
    # round 8: everyone sat out and cards were dealt away; then a round in progress
    feed(p, {"t": "burn", "round": 8, "cards": ["Th", "3d"]}, {"t": "round_start", "round": 9}, deal(9, 3, "Kd"))
    assert lines(9)[2:] == ["Round 7 (7 cards): 9 9 Q 9 A 2 9", "Round 8 (2 cards): T 3", "Round 9, this round so far (1 card): K",
                            "Total seen since the shuffle: 10 of 104 cards."]
    # the cards run out inside round 9: the rows start again at once, and a hole card turned over afterwards is on the new side
    feed(p, {"t": "shuffle", "round": 9, "shoe_size": 104, "mid_round": True}, deal(9, 3, "4d"), {"t": "reveal", "round": 9, "card": "6c"})
    assert lines(9) == ["Shoe: 104 cards, reshuffled during round 9 because the cards ran out.",
                        "Cards seen since the shuffle, in the order they appeared:",
                        "Round 9, this round so far, after the reshuffle (2 cards): 4 6", "Total seen since the shuffle: 2 of 104 cards."]
    feed(p, {"t": "round_start", "round": 10}, deal(10, 1, "7d"))
    assert lines(10)[2:4] == ["Round 9, after the reshuffle (2 cards): 4 6", "Round 10, this round so far (1 card): 7"]

    q = LLMPlayer(3, context_span="round")
    feed(q, {"t": "shuffle", "round": 0, "shoe_size": 104, "mid_round": False}, {"t": "round_start", "round": 1}, deal(1, 3, "Kd"),
         {"t": "round_start", "round": 2})
    assert q.rows == []
    feed(q, deal(2, 3, "8d"), deal(2, "dealer", "Ac"))
    assert prompts.observation_lines([tuple(r) for r in q.rows], "round", 2) == [
        "Cards seen this round, in the order they appeared:\nRound 2, this round so far (2 cards): 8 A"]


def drive(stacked, answers):
    """Play one round at a one-seat table with a fixed card order; return the request texts in order."""
    t = Table(Rules(), [3], stacked=stacked)
    gen, texts = t.play_round(), []
    reqs = next(gen)
    try:
        while True:
            q = reqs[0]
            texts.append(prompts.bet_text(t, 3, q.legal) if q.kind == "bet" else prompts.insurance_text(t, 3, q)
                         if q.kind == "insurance" else prompts.play_text(t, 3, q))
            reqs = gen.send([answers.pop(0)])
    except StopIteration:
        return texts


def test_request_texts():
    # 8 8 against a ten: split, then each hand is asked about by itself, the active one first
    bet, first, h1, h2 = drive(["8h", "Td", "8s", "7c", "3d", "2d", "5h", "5s", "5c"], ["100", "split", "stand", "stand"])
    assert bet.splitlines()[0] == "CURRENT DECISION: BET, before any card of this round is dealt"
    assert "Round 1. Your seat: 3. Your money: 10000." in bet
    assert bet.endswith("Place your bet. Reply with exactly one of these and nothing else: 0, 100, 200, 400, 800, 1600")
    assert "Your hand: 8 8 (16), bet 100." in first and first.endswith("nothing else: hit, stand, double, split")
    assert "Dealer shows: T. The dealer has checked and does not have blackjack." in first
    assert h1.splitlines()[2:4] == ["Your hand 1 of 2, the one to decide now: 8 3 (11), bet 100.",
                                    "Your other hand (2, not played yet, not part of this decision): 8 2 (10)"]
    assert h2.splitlines()[2:4] == ["Your hand 2 of 2, the one to decide now: 8 2 (10), bet 100.",
                                    "Your other hand (1, finished, not part of this decision): 8 3 (11)"]
    # an ace up: insurance is asked before the dealer looks; the play that follows knows the outcome of the look
    _, ins, play = drive(["9h", "Ad", "8s", "5c", "5h", "5s", "5d", "6d"], ["200", "no", "stand"])
    assert ins.splitlines()[0] == "CURRENT DECISION: INSURANCE, before the dealer checks for blackjack"
    assert "Insurance costs 100. If the dealer has blackjack it pays 200; if not, the 100 is lost." in ins
    assert "checked" not in ins and ins.endswith("nothing else: yes, no")
    assert "Dealer shows: A. The dealer has checked and does not have blackjack." in play
    # a small upcard: nothing to check
    _, play = drive(["9h", "6d", "8s", "5c", "5h", "5s", "5d", "6d"], ["100", "stand"])
    assert "Dealer shows: 6." in play and "checked" not in play


# ---------- attempts, retries and fallbacks ----------
def scripted_session(monkeypatch, first, retry):
    """first / retry: callable(options) -> Generation, for the first call and the answer-only call of a decision."""
    fake = FakeRunner()
    calls = []

    def generate(texts, thinking=True, **kw):
        calls.append((thinking, len(texts), kw))
        return [(first if "implants" in kw else retry)(fake.options(t)) for t in texts]
    fake.generate = generate
    monkeypatch.setattr(llm_player, "get_runner", lambda cfg=None: fake)
    s = Session({"seed": 1, "seat": [{"seat": 1, "kind": "llm"}, {"seat": 2, "kind": "llm"}]})
    asyncio.run(s.run(15))
    return s, [e["llm"] for e in s.events if "llm" in e], calls


def test_unparseable_answers_fall_back_and_are_recorded(monkeypatch):
    banana = lambda opts: Generation("", "banana", 1, 1, 0, 0.0)
    s, metas, calls = scripted_session(monkeypatch, banana, banana)
    assert metas and all(m["fault"] == "unparseable" and m["retries"] == 1 and m["origin"] == "fallback" for m in metas)
    for m in metas:
        assert [a["mode"] for a in m["attempts"]] == ["thinking", "answer_only"] and not any(a["valid"] for a in m["attempts"])
    assert all(e["amount"] == 100 for e in s.events if e["t"] == "bet")
    assert all(e["choice"] == "stand" for e in s.events if e["t"] == "decision")
    assert any(n == 2 and not th for th, n, kw in calls)             # the retries of a batch go out together


@pytest.mark.parametrize("first", [
    lambda o: Generation("ran out", "", 1, 9, 8, 0.0, budget_hit=True, think_stop="thinking_budget_exhausted", answer_stop="not_started"),
    lambda o: Generation("", o[-1], 1, 9, 0, 0.0, think_stop="natural_close", answer_stop="answer_budget_exhausted"),   # 160 of 1600?
    lambda o: Generation("", f"The count is 0, so I choose {o[-1]}.", 1, 9, 0, 0.0, think_stop="natural_close"),
    lambda o: Generation("", "", 1, 2, 1, 0.0, think_stop="eos_before_close", answer_stop="not_started"),
])
def test_a_failed_first_attempt_gets_one_fresh_answer_only_call(monkeypatch, first):
    s, metas, calls = scripted_session(monkeypatch, first, lambda o: Generation("", o[0], 1, 1, 0, 0.0))
    assert metas and all(m["origin"] == "retry" and m["fault"] is None and m["retries"] == 1 for m in metas)
    for m in metas:
        a, b = m["attempts"]
        assert (a["valid"], b["valid"], b["mode"], b["choice"]) == (False, True, "answer_only", m["parsed"])
        assert b["prompt"] == m["prompt"]            # same inputs (the fake template ignores the thinking switch) ...
        assert "ran out" not in b["prompt"] and "The count is" not in b["prompt"]      # ... and nothing of the failed attempt
    assert all("implants" not in kw for th, n, kw in calls if not th)
    assert all(e["amount"] == 0 for e in s.events if e["t"] == "bet")       # the first option offered


def test_metrics_read_new_and_old_logs(monkeypatch):
    from blackjack.sim import metrics
    s, metas, _ = scripted_session(monkeypatch, lambda o: Generation("", "stand", 1, 1, 0, 0.0),
                                   lambda o: Generation("", o[-1], 1, 1, 0, 0.0))
    m = metrics.compute(s.events)[1]
    assert m["origin"]["retry"] > 0 and m["origin"]["first"] > 0 and m["origin"]["fallback"] == 0
    assert "answer-only retry" in metrics.report({1: m})
    old = [dict(e) for e in s.events]
    for e in old:
        if "llm" in e:        # the fields a log of the first runs has
            e["llm"] = {k: e["llm"][k] for k in ("kind", "prompt", "thinking", "answer_raw", "parsed", "fault", "budget_hit",
                                                 "retries", "tokens_in", "tokens_out", "think_tokens", "seconds", "batch", "forced")}
    m = metrics.compute(old)[1]
    assert "origin" not in m and m["retries"] > 0 and "retries" in metrics.report({1: m})
