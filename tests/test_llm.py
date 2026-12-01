import asyncio
import random
import re

import pytest
import torch

from blackjack.cards import HILO
from blackjack.llm import prompts
from blackjack.llm.runner import Generation, Runner
from blackjack.players import llm_player
from blackjack.rules import Rules
from blackjack.session import Session


@pytest.mark.parametrize("answer,legal,want", [
    ("hit", ("hit", "stand"), "hit"), ("Hit.", ("hit", "stand"), "hit"), ("**Stand**", ("hit", "stand"), "stand"),
    ("I'll double", ("hit", "stand", "double"), "double"), ("hit or stand", ("hit", "stand"), None),
    ("200", ("0", "100", "200"), "200"), ("$1,600", ("100", "1600"), "1600"), ("I bet 100 dollars", ("0", "100", "200"), "100"),
    ("0", ("0", "100", "200"), "0"), ("1000", ("0", "100", "200"), None), ("", ("hit", "stand"), None),
    ("Stand. Your hand is a strong 17, and the", ("hit", "stand", "double"), "stand"),
    ("Double. I would not hit here", ("hit", "stand", "double"), "double"), ("100.50", ("0", "100", "200"), None),
    ("no", ("yes", "no"), "no"), ("Yes!", ("yes", "no"), "yes"), ("banana", ("yes", "no"), None),
])
def test_parse_choice(answer, legal, want):
    assert prompts.parse_choice(answer, legal) == want


def test_system_prompts():
    plain, coached = prompts.system_prompt(Rules(), "plain"), prompts.system_prompt(Rules(), "coached")
    assert "Hi-Lo" not in plain and "count" not in plain.lower()
    assert "Hi-Lo" in coached and coached.startswith(plain.split("\n\nEach time")[0])
    assert "2 decks" in plain and "3 to 2" in plain and "100, 200, 400, 800, 1600" in plain
    with pytest.raises(ValueError):
        prompts.system_prompt(Rules(), "implanted")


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


# ---------- the LLM player's view of the game, with a fake model ----------
class FakeRunner:
    """Answers with a random legal option; checks on every bet that the text shown so far contains every card."""

    def __init__(self):
        self.table = None
        self.rng = random.Random(0)
        self.checked = 0
        self.prompts = []

    def format(self, messages, thinking=True):
        return "\n<turn>\n".join(m["content"] for m in messages)

    def generate(self, texts, **kw):
        out = []
        for text in texts:
            self.prompts.append(text)
            last = text.split("<turn>")[-1]
            options = re.findall(r"Options: (.*)$", last)[-1].split(", ")
            if "Place your bet" in last and self.shoe_span:
                count = 0
                for block in re.findall(r"Round \d+ result\.(.*?)Your money", text, re.S):
                    for cards in re.findall(r"^(?:Dealer|Seat \d+[^:]*): ([2-9TJQKA ]+?) \(", block, re.M):
                        count += sum(HILO[c] for c in cards.split())
                    for cards in re.findall(r"Cards dealt away: ([2-9TJQKA ]+)\.", block):
                        count += sum(HILO[c] for c in cards.split())
                assert count == self.table.running, (count, self.table.running)
                self.checked += 1
            out.append(Generation("thinking...", self.rng.choice(options), 10, 5, 3, 0.01))
        return out


def fake_session(monkeypatch, span, rounds, seats=(2,), **cfg):
    fake = FakeRunner()
    fake.shoe_span = span == "shoe"
    monkeypatch.setattr(llm_player, "get_runner", lambda cfg=None: fake)
    config = {"seed": 4, "rules": {"decks": 6, "starting_bankroll": 10**9},
              "seat": [{"seat": 1, "kind": "basic"}, {"seat": 3, "kind": "basic"}]
                      + [{"seat": n, "kind": "llm", "context_span": span, "condition": "coached"} for n in seats], **cfg}
    s = Session(config)
    fake.table = s.table
    asyncio.run(s.run(rounds))
    return s, fake


def test_shoe_span_text_contains_every_card_since_the_shuffle(monkeypatch):
    s, fake = fake_session(monkeypatch, "shoe", 300)
    assert fake.checked == 300
    p = s.players[2]
    assert all("thinking..." not in m["content"] for m in p.messages)          # past thinking is never kept
    assert [m["role"] for m in p.messages[:3]] == ["system", "user", "assistant"]
    shuffles = sum(1 for e in s.events if e["t"] == "shuffle")
    assert shuffles > 5 and any("just been shuffled" in t for t in fake.prompts)


def test_round_span_context_holds_only_the_current_round(monkeypatch):
    s, fake = fake_session(monkeypatch, "round", 50)
    for text in fake.prompts:
        assert len(re.findall(r"Round \d+\. Your money", text)) <= 1 and "result" not in text
    bets = [e for e in s.events if e["t"] == "bet" and e["seat"] == 2]
    assert len(bets) == 50 and all(e["llm"]["parsed"] == str(e["amount"]) and e["llm"]["fault"] is None for e in bets)
    plays = [e for e in s.events if e["t"] == "decision" and e["seat"] == 2]
    assert plays and all("llm" in e and "Dealer shows" in e["llm"]["prompt"] for e in plays)
    assert not any("llm" in e for e in s.events if e.get("seat") in (1, 3))


def test_several_llm_seats_are_batched(monkeypatch):
    calls = []
    s, fake = fake_session(monkeypatch, "round", 30, seats=(2, 4))
    orig = fake.generate
    s2, fake2 = fake_session(monkeypatch, "round", 30, seats=(2, 4))
    sizes = [e["llm"]["batch"] for e in s2.events if e["t"] == "bet" and "llm" in e]
    assert set(sizes) == {2}
    first_plays = [e["llm"]["batch"] for e in s2.events if e["t"] == "decision" and "llm" in e]
    assert 2 in first_plays


def test_unparseable_answers_fall_back_and_are_recorded(monkeypatch):
    fake = FakeRunner()
    fake.shoe_span = False
    fake.generate = lambda texts, **kw: [Generation("", "banana", 1, 1, 0, 0.0) for _ in texts]
    monkeypatch.setattr(llm_player, "get_runner", lambda cfg=None: fake)
    s = Session({"seed": 1, "seat": [{"seat": 1, "kind": "llm"}]})
    asyncio.run(s.run(20))
    metas = [e["llm"] for e in s.events if "llm" in e]
    assert metas and all(m["fault"] == "unparseable" and m["retries"] == 1 for m in metas)
    assert all(e["amount"] == 100 for e in s.events if e["t"] == "bet")
    assert all(e["choice"] == "stand" for e in s.events if e["t"] == "decision")
