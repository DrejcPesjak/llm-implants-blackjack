import asyncio
import random
import re

import pytest
import torch

from blackjack.cards import HILO
from blackjack.llm import prompts
from blackjack.llm.runner import Generation, Runner, get_runner
from blackjack.players import llm_player
from blackjack.players.reference_counter import ReferenceCounter
from blackjack.rules import Rules
from blackjack.session import Session


@pytest.mark.parametrize("answer,legal,want", [
    ("[hit] Running count -1, 16 against a 9.", ("hit", "stand"), "hit"), ("[100]", ("0", "100", "200"), "100"),
    ("[ Stand ] 19.", ("hit", "stand"), "stand"), ("[0] Running count -3, true count about -1.4.", ("0", "100"), "0"),
    ("[1600] Running count +9, true count abo", ("100", "1600"), "1600"),          # cut off at the answer cap
    ("Running count 0. [100]", ("0", "100", "200"), "100"),                        # the choice is what is in the brackets
    ("[yes] Running count +5.", ("yes", "no"), "yes"),
    # no brackets, or something in them that is not on offer: not an answer
    ("hit", ("hit", "stand"), None), ("The running count is 0, so I bet 100.", ("0", "100", "200"), None),
    ("[stand]", ("0", "100", "200"), None), ("[1600]", ("0", "100", "200"), None), ("[bet 100]", ("0", "100"), None),
    ("[hit or stand]", ("hit", "stand"), None), ("", ("hit", "stand"), None), ("[]", ("hit", "stand"), None),
])
def test_parse_choice(answer, legal, want):
    assert prompts.parse_choice(answer, legal) == want


def test_answer_line_and_stated_count():
    assert prompts.answer_line("\n\n[hit] Running count -1, 16 against a 9.\nAnd more") == "[hit] Running count -1, 16 against a 9."
    assert prompts.answer_line("  \n") == ""
    count, parts = prompts.stated_count, prompts.count_parts
    assert parts("[hit] Count 0 -1 = -1. 16 against a 9.") == (0, -1, -1) and count("[hit] Count 0 -1 = -1. 16 against a 9.") == -1
    assert parts("[200] Count +5 -1 = +4, true count +2.7.") == (5, -1, 4) and parts("[no] count: -2 +0 = -2") == (-2, 0, -2)
    assert parts("[stand] Count +2. 17 against a 5.") is None and count("[stand] Count +2. 17 against a 5.") == 2
    assert count("[hit] Running count -1, 16 against a 9.") == -1 and count("[100] Running count +4, true count about +2.7.") == 4
    assert count("[0] running count is 0, new shoe.") == 0 and count("[100] Running count: +12.") == 12
    assert count("[stand] 17 against a 6.") is None and count("[100] Running count unknown, 100 it is.") is None
    assert count("[stand] True count is 0.") is None


def test_system_prompts():
    plain, coached = prompts.system_prompt(Rules(), "plain"), prompts.system_prompt(Rules(), "coached")
    assert "Hi-Lo" not in plain and "count" not in plain.lower()
    assert "Hi-Lo" in coached and coached.startswith(plain.split("\n\nAnswer in one line")[0])
    assert "There is no \"user\"" in plain and "[stand] Count -1 +3 = +2. 19." in coached and "[stand] 19." in plain
    assert "2 decks" in plain and "3 to 2" in plain and "100, 200, 400, 800, 1600" in plain
    assert "worth 10" in plain and "1 or 11" in plain and "pays 2 to 1" in plain
    assert "[choice] Count <before> <change> = <now>." in coached and "[choice] <a few words of reason>" in plain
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


def test_one_line_answers_stop_at_the_line_break(tiny):
    nl, word = tiny.tok.encode("\n")[0], tiny.tok.encode(" word")[0]
    g = tiny.generate(["x"], max_answer=20, implants=[Script([nl, nl, word, word, nl, word])], stop_at_newline=True)[0]
    assert (g.answer, g.answer_stop, g.answer_tokens) == ("word word", "newline", 5)      # leading blank lines do not end it
    g = tiny.generate(["x"], max_answer=4, implants=[Script([word] * 9)], stop_at_newline=True)[0]
    assert (g.answer_stop, g.answer_tokens) == ("answer_budget_exhausted", 4)


def test_the_runner_writes_the_opening_bracket(thinker):
    r, a, b, c = thinker
    eos = next(iter(r.eos_ids))
    seen = []
    rows = [Script([a, c, b]),               # closes its own thought: the runner adds a blank line and the bracket
            Script([a] + [c] * 20)]          # runs out: the runner closes the thought and adds the bracket
    out = r.generate(["x", "x"], thinking=True, max_think=4, max_answer=3, implants=rows, close_on_budget=True,
                     answer_prefix="[", on_text=lambda row, ph, piece: seen.append((row, ph, piece)))
    assert all(g.answer.startswith("[") and g.answer_tokens <= 3 for g in out)
    assert (out[0].think_stop, out[1].think_stop) == ("natural_close", "thinking_budget_exhausted")
    assert out[0].framing == len(r.tok.encode("\n\n")) + len(r.tok.encode("[")) and out[1].framing == 3 + len(r.tok.encode("["))
    assert (0, "answer", "[") in seen and (1, "answer", "[") in seen
    g = r.generate(["x"], thinking=False, max_answer=3, answer_prefix="[", implants=[Script([])])[0]      # no thinking at all
    assert g.answer.startswith("[") and g.think_stop == "disabled" and g.framing == len(r.tok.encode("["))


# ---------- the LLM player's view of the game, with a fake model ----------
CARDS = re.compile(r"^  [A-Z][A-Za-z0-9, ]*: +([2-9TJQKA](?: [2-9TJQKA])*)$", re.M)


class FakeRunner:
    """Answers with a random legal option; checks on every call that the cards shown so far add up to the real count."""

    def __init__(self, script=None):
        self.table = None
        self.rng = random.Random(0)
        self.checked = 0
        self.prompts = []
        self.calls = []
        self.shoe_span = False
        self.script = list(script) if script else None       # fixed choices, in order

    def format(self, messages, thinking=True):
        return "\n<turn>\n".join(m["content"] for m in messages)

    def options(self, text):
        return re.findall(r"\[([^\]]+)\]", re.findall(r"^Answer with one of: (.*)$", text, re.M)[-1])

    def answer(self, text) -> Generation:
        choice = self.script.pop(0) if self.script else self.rng.choice(self.options(text))
        now = self.table.running
        return Generation("thinking...", f"[{choice}] Count +0 {now:+d} = {now:+d}. test.", 10, 5, 3, 0.01)

    def generate(self, texts, **kw):
        self.calls.append((len(texts), kw))
        out = []
        for text in texts:
            self.prompts.append(text)
            turns = text.split("\n<turn>\n")
            assert len(turns) % 2 == 0                         # system, then user / assistant pairs, then the open request
            if self.shoe_span:
                shown = [c for cards in CARDS.findall(text) for c in cards.split()]
                assert sum(HILO[c] for c in shown) == self.table.running and len(shown) == self.table.seen
                seen = re.findall(r"^Cards seen: (\d+) of \d+$", turns[-1], re.M)
                assert not seen or int(seen[-1]) == self.table.seen
                self.checked += 1
            out.append(self.answer(text))
        return out


def fake_session(monkeypatch, span, rounds, seats=(2,), rules=None, fake=None, **cfg):
    fake = fake or FakeRunner()
    fake.shoe_span = span == "shoe"
    monkeypatch.setattr(llm_player, "get_runner", lambda cfg=None: fake)
    config = {"seed": 4, "rules": rules or {"decks": 6, "starting_bankroll": 10**9},
              "seat": [{"seat": 1, "kind": "basic"}, {"seat": 3, "kind": "basic"}]
                      + [{"seat": n, "kind": "llm", "context_span": span, "condition": "coached"} for n in seats], **cfg}
    s = Session(config)
    fake.table = s.table
    asyncio.run(s.run(rounds))
    return s, fake


def test_shoe_span_conversation_shows_every_card_since_the_shuffle_exactly_once(monkeypatch):
    s, fake = fake_session(monkeypatch, "shoe", 300)
    assert fake.checked > 450                                    # every bet, play and insurance request
    shuffles = sum(1 for e in s.events if e["t"] == "shuffle")
    assert shuffles > 5 and sum(1 for t in fake.prompts if t.count("<turn>") == 1 and "NEW SHOE: 312 cards" in t) == shuffles
    longest = max(fake.prompts, key=len)
    assert longest.count("<turn>") > 40 and "test." in longest          # the one-line answers stay in the conversation
    for text in fake.prompts:
        assert "thinking..." not in text                                # the thinking never does
        user = "\n".join(text.split("\n<turn>\n")[1::2])
        assert not re.search(r"stood|drew|doubled|Seat \d+: +[^2-9TJQKA ]", user)          # other seats: cards only
    assert all(kw.get("close_on_budget") and kw.get("stop_at_newline") and kw.get("answer_prefix") == "[" for _, kw in fake.calls)
    # at a bet the table is said to be empty, and the previous round is closed off
    bets = [t.split("\n<turn>\n")[-1] for t in fake.prompts if "BET\nNo cards have been dealt in round" in t.split("\n<turn>\n")[-1]]
    assert len(bets) == 300 and sum("is over. All cards are cleared from the table.\n\nROUND" in b for b in bets) > 280
    assert sum("Last round before the shuffle: you " in b for b in bets) == shuffles - 1


def test_cards_still_add_up_when_some_answers_are_unusable(monkeypatch):
    class Flaky(FakeRunner):
        def answer(self, text):
            return Generation("", "no brackets here", 1, 1, 0, 0.0) if self.rng.random() < 0.3 else super().answer(text)
    fake = Flaky()
    s, fake = fake_session(monkeypatch, "shoe", 200, seats=(2, 4), fake=fake)
    metas = [e["llm"] for e in s.events if "llm" in e]
    assert sum(m["origin"] == "fallback" for m in metas) > 100 and fake.checked > 400
    assert any("You gave no valid answer to the last request. The table bet 100 for you." in t for t in fake.prompts)
    assert not any("no brackets here" in t for t in fake.prompts)
    # what the log says each message added is what the engine's count moved by between kept answers
    for seat in (2, 4):
        total = 0
        for e in s.events:
            if e["t"] == "shuffle":
                total = 0
            if e.get("seat") == seat and "llm" in e and e["llm"]["origin"] == "first":
                total += e["llm"]["cards_change"]
                assert total == e["llm"]["running_count"]


def test_shuffle_in_the_middle_of_a_round_starts_the_conversation_again(monkeypatch):
    # one deck dealt to the last card with five players: the shoe runs dry inside rounds
    s, fake = fake_session(monkeypatch, "shoe", 120, seats=(2, 4, 5),
                           rules={"decks": 1, "penetration": 1.0, "starting_bankroll": 10**9})
    assert any(e["t"] == "shuffle" and e["mid_round"] for e in s.events) and fake.checked > 200
    assert any("shuffled in the middle of round" in t for t in fake.prompts)


def test_round_span_conversation_holds_only_the_current_round(monkeypatch):
    s, fake = fake_session(monkeypatch, "round", 50)
    for text in fake.prompts:
        assert len(set(re.findall(r"ROUND (\d+):", text))) == 1 and ": END" not in text and "Cards seen" not in text
    bets = [e for e in s.events if e["t"] == "bet" and e["seat"] == 2]
    assert len(bets) == 50 and all(e["llm"]["parsed"] == str(e["amount"]) and e["llm"]["fault"] is None for e in bets)
    assert all(e["llm"]["origin"] == "first" and e["llm"]["retries"] == 0 for e in bets)
    plays = [e for e in s.events if e["t"] == "decision" and e["seat"] == 2]
    assert plays and all("llm" in e and "YOUR TURN" in e["llm"]["prompt"] for e in plays)
    assert all(e["llm"]["stated_count"] == e["llm"]["running_count"] for e in plays)       # the fake writes the true count
    assert not any("llm" in e for e in s.events if e.get("seat") in (1, 3))


def test_several_llm_seats_are_batched(monkeypatch):
    s, fake = fake_session(monkeypatch, "round", 30, seats=(2, 4))
    sizes = [e["llm"]["batch"] for e in s.events if e["t"] == "bet" and "llm" in e]
    assert set(sizes) == {2}
    first_plays = [e["llm"]["batch"] for e in s.events if e["t"] == "decision" and "llm" in e]
    assert 2 in first_plays


def stacked(monkeypatch, cards, script, rounds=1, seats=None):
    """Play a fixed card order with one LLM seat (3) answering from a script; the user messages it got, in order."""
    fake = FakeRunner(script)
    monkeypatch.setattr(llm_player, "get_runner", lambda cfg=None: fake)
    s = Session({"seed": 1, "stacked": cards, "seat": seats or [{"seat": 3, "kind": "llm", "context_span": "shoe", "condition": "coached"}]})
    fake.table = s.table
    fake.shoe_span = True
    asyncio.run(s.run(rounds))
    return [t.split("\n<turn>\n")[-1] for t in fake.prompts], s


OPTS = "Answer with one of: [0] [100] [200] [400] [800] [1600]"


def test_blocks_of_a_split_round(monkeypatch):
    users, s = stacked(monkeypatch, ["8h", "Td", "8s", "7c", "3d", "2d", "5h", "5s", "5c"], ["100", "split", "stand", "stand"])
    assert users[0] == f"NEW SHOE: 9 cards\n\nROUND 1: BET\nNo cards have been dealt in round 1 yet.\nYour money: 10000\nCards seen: 0 of 9\n{OPTS}"
    assert users[1] == ("ROUND 1: YOUR TURN\nCards dealt in round 1:\n  You:    8 8\n  Dealer: T\n"
                        "The dealer does not have blackjack (the hidden card is not an ace). The round goes on.\n"
                        "Your hand: 8 8 = 16\nDealer shows: T (worth 10)\nAnswer with one of: [hit] [stand] [double] [split]")
    assert users[2] == ("ROUND 1: YOUR TURN, HAND 1 OF 2\nNew cards since your last turn:\n  You, hand 1: 3\n  You, hand 2: 2\n"
                        "Your hand: 8 3 = 11\nYour other hand: 8 2 = 10, not played yet\nDealer shows: T (worth 10)\n"
                        "Answer with one of: [hit] [stand] [double]")
    assert users[3] == ("ROUND 1: YOUR TURN, HAND 2 OF 2\nYour hand: 8 2 = 10\nYour other hand: 8 3 = 11, finished\n"
                        "Dealer shows: T (worth 10)\nAnswer with one of: [hit] [stand] [double]")
    assert s.players[3].pending == ("ROUND 1: END\nLast cards of round 1:\n  Dealer: 7\nDealer total: 17\n"
                                    "You: hand 1 lost 100; hand 2 lost 100\nRound 1 is over. All cards are cleared from the table.")
    assert [m["role"] for m in s.players[3].history] == ["system"] + ["user", "assistant"] * 4
    assert s.players[3].history[2]["content"] == "[100] Count +0 +0 = +0. test."


def test_blocks_of_insurance_a_hit_and_the_next_bet(monkeypatch):
    cards = ["9h", "Ad", "4s", "5c", "5h", "8s", "5d",          # round 1: 9 4 against an ace; hit 5 (18); dealer A 5 8 5 = 19
             "Kh", "Qd", "Ks", "Ac",                             # round 2: dealer blackjack
             "2c", "3c", "4c", "5c", "6c", "7c"]
    users, s = stacked(monkeypatch, cards, ["200", "no", "hit", "stand", "100", "0"], rounds=2)
    assert users[1] == ("ROUND 1: INSURANCE\nCards dealt in round 1:\n  You:    9 4\n  Dealer: A\nYour hand: 9 4 = 13\n"
                        "Dealer shows: A (worth 1 or 11)\n"
                        "Insurance costs 100. It pays 200 if the dealer has blackjack; otherwise the 100 is lost.\nAnswer with one of: [yes] [no]")
    assert users[2] == ("ROUND 1: YOUR TURN\nThe dealer does not have blackjack (the hidden card is not worth 10). The round goes on.\n"
                        "Your hand: 9 4 = 13\nDealer shows: A (worth 1 or 11)\nAnswer with one of: [hit] [stand] [double]")
    assert users[3] == ("ROUND 1: YOUR TURN\nNew cards since your last turn:\n  You: 5\nYour hand: 9 4 5 = 18\n"
                        "Dealer shows: A (worth 1 or 11)\nAnswer with one of: [hit] [stand]")
    assert users[4] == ("ROUND 1: END\nLast cards of round 1:\n  Dealer: 5 8 5\nDealer total: 19\nYou: lost 200\n"
                        "Round 1 is over. All cards are cleared from the table.\n\n"
                        f"ROUND 2: BET\nNo cards have been dealt in round 2 yet.\nYour money: 9800\nCards seen: 7 of 17\n{OPTS}")
    # the dealer has blackjack: nothing to decide, the whole round arrives with the next bet request
    assert s.players[3].pending == ("ROUND 2: END\nCards of round 2:\n  You:    K K\n  Dealer: Q A\nDealer: blackjack\nYou: lost 100\n"
                                    "Round 2 is over. All cards are cleared from the table.")
    assert s.players[3].last_own == "lost 100 (the dealer had blackjack)"
    assert prompts.shoe_block(104, last=s.players[3].last_own) == "NEW SHOE: 104 cards\nLast round before the shuffle: you lost 100 (the dealer had blackjack)."


def test_blocks_show_other_seats_as_cards_only_and_a_sit_out(monkeypatch):
    seats = [{"seat": 1, "kind": "basic"}, {"seat": 3, "kind": "llm", "context_span": "shoe"}, {"seat": 5, "kind": "basic"}]
    cards = ["Th", "9d", "6s", "8c", "Td", "9c", "7c",          # seat 1: T 8, seat 5: 9 T, dealer 6 up, 9 down, draws 7
             *["Th", "Td", "Ts", "Tc", "9h", "8h", "7h"] * 3]     # plenty for round 2
    users, s = stacked(monkeypatch, cards, ["0", "0"], rounds=2, seats=seats)
    end, bet = users[1].split("\n\n")
    assert end == ("ROUND 1: END\nCards of round 1:\n  Seat 1: T 8\n  Seat 5: 9 T\n  Dealer: 6 9 7\nDealer total: bust\nYou: sat out\n"
                   "Round 1 is over. All cards are cleared from the table.")
    assert bet == f"ROUND 2: BET\nNo cards have been dealt in round 2 yet.\nYour money: 10000\nCards seen: 7 of 28\n{OPTS}"


def test_a_turn_without_a_usable_answer_leaves_no_trace_and_its_cards_come_again(monkeypatch):
    # bet ok; the first play answer is unusable (the table stands for the seat); then the round ends and the next bet is asked
    cards = ["9h", "6d", "8s", "Tc", "Th", "Td", "Ts", "Tc", "9h", "8h", "7h", "6h"]
    users, s = stacked(monkeypatch, cards, ["100", "banana", "100", "stand"], rounds=2)
    assert users[1].startswith("ROUND 1: YOUR TURN\nCards dealt in round 1:\n  You:    9 8\n  Dealer: 6\n")
    # nothing of the failed turn is in the conversation; its cards are listed with the rest of the round, once
    assert users[2] == ("You gave no valid answer to the last request. The table chose stand for you.\n\n"
                        "ROUND 1: END\nCards of round 1:\n  You:    9 8\n  Dealer: 6 T T\nDealer total: bust\nYou: won 100\n"
                        "Round 1 is over. All cards are cleared from the table.\n\n"
                        f"ROUND 2: BET\nNo cards have been dealt in round 2 yet.\nYour money: 10100\nCards seen: 5 of 12\n{OPTS}")
    history = s.players[3].history
    assert [m["role"] for m in history[:5]] == ["system", "user", "assistant", "user", "assistant"]
    assert "banana" not in str(history) and history[3]["content"] == users[2]
    metas = [e["llm"] for e in s.events if "llm" in e]
    assert [m["origin"] for m in metas[:3]] == ["first", "fallback", "first"] and metas[1]["note"] is None


# ---------- answers that cannot be used ----------
def scripted_session(monkeypatch, make):
    """make: callable(options) -> Generation for every call."""
    fake = FakeRunner()
    fake.answer = lambda text: make(fake.options(text))
    monkeypatch.setattr(llm_player, "get_runner", lambda cfg=None: fake)
    s = Session({"seed": 1, "seat": [{"seat": 1, "kind": "llm"}, {"seat": 2, "kind": "llm"}]})
    fake.table = s.table
    asyncio.run(s.run(15))
    return s, [e["llm"] for e in s.events if "llm" in e], fake


def test_unusable_answers_fall_back_without_a_second_call(monkeypatch):
    s, metas, fake = scripted_session(monkeypatch, lambda o: Generation("", "I think the count is 0, so 100.", 1, 1, 0, 0.0))
    assert metas and all(m["fault"] == "unparseable" and m["retries"] == 0 and m["origin"] == "fallback" for m in metas)
    assert all(len(m["attempts"]) == 1 and not m["attempts"][0]["valid"] for m in metas)
    assert all(e["amount"] == 100 for e in s.events if e["t"] == "bet")
    assert all(e["choice"] == "stand" for e in s.events if e["t"] == "decision")
    assert len(fake.calls) == sum(1 for m in metas) / 2 or all(n in (1, 2) for n, _ in fake.calls)
    # nothing unusable is kept: the conversation never gets beyond the system message
    assert all(len(p.history) == 1 for p in s.players.values())


def test_a_cut_off_thought_or_a_cut_off_line_still_counts(monkeypatch):
    def make(o):
        return Generation("ran out", f"[{o[-1]}] Running count +3, true cou", 1, 9, 8, 0.0, budget_hit=True,
                          think_stop="thinking_budget_exhausted", answer_stop="answer_budget_exhausted", framing=3)
    s, metas, fake = scripted_session(monkeypatch, make)
    assert metas and all(m["origin"] == "first" and m["fault"] is None and m["budget_hit"] and m["stated_count"] == 3 for m in metas)
    assert all(e["amount"] > 0 for e in s.events if e["t"] == "bet")
    assert "ran out" not in fake.prompts[-1] and "true cou" in fake.prompts[-1]


def test_metrics_read_new_and_old_logs(monkeypatch):
    from blackjack.sim import metrics
    s, metas, _ = scripted_session(monkeypatch, lambda o: Generation("", "[stand] 17.", 1, 1, 0, 0.0))
    m = metrics.compute(s.events)[1]
    assert m["origin"]["fallback"] > 0 and m["origin"]["first"] > 0 and m["origin"]["retry"] == 0
    assert "fallback" in metrics.report({1: m})
    old = [dict(e) for e in s.events]
    for e in old:
        if "llm" in e:        # the fields a log of the first runs has
            e["llm"] = {k: e["llm"][k] for k in ("kind", "prompt", "thinking", "answer_raw", "parsed", "fault", "budget_hit",
                                                 "retries", "tokens_in", "tokens_out", "think_tokens", "seconds", "batch", "forced")}
    m = metrics.compute(old)[1]
    assert "origin" not in m and m["faults"] > 0 and "faults" in metrics.report({1: m})
