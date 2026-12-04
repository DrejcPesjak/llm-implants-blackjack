"""A language model at the table."""

from __future__ import annotations

import asyncio
import time

from ..cards import HILO
from ..llm import prompts
from ..llm.runner import get_runner
from .base import Player, min_bet_choice

FALLBACK = {"play": "stand", "insurance": "no"}


class LLMGroup:
    """All LLM seats of one table. Requests that arrive together become one batch."""

    def __init__(self, runner, max_think=512, max_answer=40, open_bracket=True):
        self.runner = runner
        self.max_think, self.max_answer = max_think, max_answer
        self.open_bracket = open_bracket     # the runner writes the "[" that every answer starts with
        self.players: dict[int, "LLMPlayer"] = {}
        self.sink = None      # callable(event) for live, unlogged events (streamed thinking)

    async def adecide_many(self, reqs):
        return await asyncio.to_thread(self.decide_many, reqs)

    def decide_many(self, reqs) -> list[str]:
        r = self.runner
        t0 = time.time()
        ps = [self.players[q.seat] for q in reqs]
        users = [p.user_text(q) for p, q in zip(ps, reqs)]
        texts = [r.format(p.history + [{"role": "user", "content": u}], thinking=p.thinking) for p, u in zip(ps, users)]
        stream = None
        if self.sink:
            def stream(row, phase, piece):
                self.sink({"t": "thought_delta", "seat": ps[row].seat, "phase": phase, "text": piece})
            for p, q, text in zip(ps, reqs, texts):
                self.sink({"t": "llm_prompt", "seat": p.seat, "kind": q.kind, "prompt": text})
        # rows that think and rows that do not cannot share a template pass
        gens = [None] * len(reqs)
        sizes = [0] * len(reqs)
        for flag in (True, False):
            rows = [k for k, p in enumerate(ps) if p.thinking == flag]
            if rows:
                # a thought that reaches the budget is closed by the runner and the model answers out of it;
                # the answer is one line, so generation stops at its line break (or at the answer cap)
                out = r.generate([texts[k] for k in rows], thinking=flag, max_think=self.max_think,
                                 max_answer=self.max_answer, implants=[ps[k].implant for k in rows],
                                 on_text=(lambda row, ph, piece, rows=rows: stream(rows[row], ph, piece)) if stream else None,
                                 close_on_budget=True, stop_at_newline=True,
                                 answer_prefix="[" if self.open_bracket else None)
                for k, g in zip(rows, out):
                    gens[k], sizes[k] = g, len(rows)

        latency = round(time.time() - t0, 3)
        choices = []
        for k, (p, q, u, g) in enumerate(zip(ps, reqs, users, gens)):
            line = prompts.answer_line(g.answer)
            choice = prompts.parse_choice(line, q.legal)
            origin = "first" if choice is not None else "fallback"      # there is no second call
            if choice is None:
                choice = min_bet_choice(q.legal) if q.kind == "bet" else FALLBACK[q.kind]
                kept = None                          # an unusable line leaves no trace in the conversation
            else:
                kept = line
            parts = prompts.count_parts(line) or (None, None, None)
            raw = g.answer if g.answer_exact is None else g.answer_exact
            p.last_meta = {
                "kind": q.kind, "condition": p.condition, "context_span": p.context_span,
                "prompt": texts[k], "thinking": g.thinking, "answer_raw": raw,
                "parsed": choice,                          # the choice that is executed
                "note": kept,                              # the line kept in the conversation
                # the count the model wrote ("Count <before> <change> = <now>"), next to what it should have been
                "stated_count": prompts.stated_count(line), "stated_before": parts[0], "stated_change": parts[1],
                "prev_stated": p.last_count,               # the count in its previous kept answer (0 after a shuffle)
                "cards_change": p.change,                  # Hi-Lo sum of the cards this message listed
                "running_count": p.table.running, "cards_seen": p.table.seen,      # ground truth at this moment
                "origin": origin,                          # first | fallback
                "fault": "unparseable" if origin == "fallback" else None,
                "think_stop": g.think_stop, "answer_stop": g.answer_stop,
                "budget_hit": g.budget_hit, "retries": 0,
                "tokens_in": g.tokens_in, "tokens_out": g.tokens_out, "think_tokens": g.think_tokens,
                "answer_tokens": g.answer_tokens, "framing": g.framing,
                "seconds": round(g.seconds / max(1, sizes[k]), 3),     # the batch's time shared out over its rows
                "latency_seconds": latency,                # from the request to the executed choice
                "batch": len(reqs), "forced": g.forced,
                "attempts": [{"mode": "thinking" if p.thinking else "answer_only", "answer_raw": raw, "choice": choice,
                              "valid": origin == "first", "think_stop": g.think_stop, "answer_stop": g.answer_stop,
                              "think_tokens": g.think_tokens, "answer_tokens": g.answer_tokens,
                              "batch": sizes[k], "batch_seconds": round(g.seconds, 3)}],
                "implant": p.implant.snapshot() if p.implant is not None else None}
            if kept is None:
                p.skip(prompts.no_answer_note(q.kind, choice))
            else:
                p.commit(u, kept)
            choices.append(choice)
        return choices

    def talk(self, p: "LLMPlayer", happened: str) -> str:
        msgs = [{"role": "system", "content": f"You are {p.persona or 'a gambler'}, a player at a blackjack table in an old saloon. "
                                              "Say one short line of table talk in character, at most 12 words. No quotes."},
                {"role": "user", "content": happened}]
        g = self.runner.generate([self.runner.format(msgs, thinking=False)], thinking=False, max_answer=24)[0]
        return g.answer.split("\n")[0].strip()


class LLMPlayer(Player):
    kind = "llm"

    def __init__(self, seat, rng=None, condition="plain", context_span="round", thinking=True,
                 talk=False, persona=None, implant=None, **_):
        super().__init__(seat, rng)
        if context_span not in ("round", "shoe"):
            raise ValueError(f"unknown context_span {context_span!r} (round, shoe)")
        self.condition, self.context_span, self.thinking = condition, context_span, thinking
        self.talk, self.persona = talk, persona
        self.implant = implant            # stage 1: always None; the seam for the implanted condition
        self.model_cfg: dict = {}
        self.table = None
        self.system = ""
        self.history: list[dict] = []     # system, then user / assistant turns since the last shuffle (or round)
        self.pending = ""                 # blocks to put in front of the next request (a new shoe, how the round ended)
        self.new: dict = {}               # cards that appeared since the last message: sort key -> (label, [ranks])
        self.seen = 0                     # cards seen since the shuffle
        self.shoe_size = None
        self.peeked = False               # the dealer has checked for blackjack and the player has not been told yet
        self.listed = False               # this round's cards have been listed to the player before
        self.mid_shuffled = False         # the shoe was shuffled inside this round
        self.change = 0                   # Hi-Lo sum of the cards seen since the last answer that was kept
        self.last_count = 0               # the count in the player's last kept answer (logging only)
        self.last_own = None              # how the last round ended for this seat, for the first message of a new shoe
        self.last_result = ""

    def attach(self, table):
        self.table = table
        if getattr(table, "llm_group", None) is None:
            cfg = self.model_cfg
            table.llm_group = LLMGroup(get_runner(cfg), cfg.get("max_think", 512), cfg.get("max_answer", 40),
                                       cfg.get("open_bracket", True))
        self.group = table.llm_group
        self.group.players[self.seat] = self
        self.system = prompts.system_prompt(table.rules, self.condition)
        self.shoe_size = table.total_cards
        self._reset()

    def _reset(self):
        self.history = [{"role": "system", "content": self.system}]

    # ---------- the table as text ----------
    def new_cards(self) -> list:
        return [self.new[k] for k in sorted(self.new)]

    def heading(self, end=False) -> str:
        """What the card list of the next block is called: it says which cards these are."""
        rnd = self.table.round
        if self.mid_shuffled:
            return "Cards dealt since the shuffle:"
        if end:
            return f"Last cards of round {rnd}:" if self.listed else f"Cards of round {rnd}:"
        return "New cards since your last turn:" if self.listed else f"Cards dealt in round {rnd}:"

    def user_text(self, req) -> str:
        t = self.table
        if req.kind == "bet":
            shoe = self.context_span == "shoe"
            body = prompts.bet_block(t.round, t.seats[self.seat].bankroll, req.legal,
                                     self.seen if shoe else None, self.shoe_size)
        elif req.kind == "insurance":
            body = prompts.insurance_block(t, self.seat, req, self.new_cards(), self.heading())
        else:
            body = prompts.play_block(t, self.seat, req, self.new_cards(), self.peeked, self.heading())
        return (self.pending + "\n\n" + body) if self.pending else body

    def commit(self, user: str, line: str):
        """Keep the exchange: what was shown and the one-line answer, never the thinking."""
        self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": line}]
        self.listed = self.listed or bool(self.new)
        self.mid_shuffled = self.mid_shuffled and not self.new
        self.pending, self.new, self.change, self.peeked = "", {}, 0, False
        count = prompts.stated_count(line)
        if count is not None:
            self.last_count = count

    def skip(self, note: str):
        """The answer was unusable: the exchange is not kept. Everything it showed is shown again with the next
        request (cards that are not in the conversation have not been listed yet), with a line on what the table did."""
        self.pending = (self.pending + "\n\n" + note) if self.pending else note

    # ---------- following the table ----------
    def _see(self, to, hand, cards):
        """Each event is delivered once, so every card is listed once, however many share a rank."""
        if to == "dealer":
            key, label = (1000, 0), "Dealer"
        elif to == "burn":
            key, label = (1001, 0), "Dealt away"
        elif to == self.seat:
            split = self.table is not None and len(self.table.seats[self.seat].hands) > 1
            key, label = (to, hand if split else 0), (f"You, hand {hand + 1}" if split else "You")
        else:
            key, label = (to, 0), f"Seat {to}"
        self.new.setdefault(key, (label, []))[1].extend(c[0] for c in cards)
        self.seen += len(cards)
        self.change += sum(HILO[c[0]] for c in cards)

    def on_event(self, ev: dict):
        t = ev["t"]
        if t == "shuffle":
            # the count starts again, and so does the conversation
            mid = bool(ev.get("mid_round"))
            self._reset()
            self.new, self.seen, self.change, self.last_count = {}, 0, 0, 0
            self.mid_shuffled, self.listed = mid, False
            self.shoe_size = ev.get("shoe_size", self.shoe_size)
            self.pending = prompts.shoe_block(self.shoe_size, ev["round"] if mid else None, self.last_own)
            if self.implant is not None and not mid:
                self.implant.reset("shoe")
        elif t == "round_start":
            self._burned = None
            self.peeked = self.listed = self.mid_shuffled = False
            if self.context_span == "round":
                self._reset()
                self.pending, self.new, self.change, self.last_count = "", {}, 0, 0
            if self.implant is not None:
                self.implant.reset("round")
        elif t == "deal":
            if ev.get("face_up") and ev.get("card"):
                self._see(ev["to"], ev.get("hand", 0), [ev["card"]])
        elif t == "reveal":
            self._see("dealer", 0, [ev["card"]])
        elif t == "burn":
            self._burned = ev["cards"]
            self._see("burn", 0, ev["cards"])
        elif t == "peek":
            self.peeked = not ev.get("dealer_blackjack")
        elif t == "round_end":
            text = prompts.end_block(self.table, self.seat, self.new_cards(), self.heading(end=True))
            self.pending = (self.pending + "\n\n" + text) if self.pending else text
            self.new = {}
            hands, insurance = prompts.own_result(self.table, self.seat)
            self.last_own = (hands + (f", insurance {insurance}" if insurance else "")
                             + (" (the dealer had blackjack)" if prompts.dealer_blackjack(self.table) else ""))
            self.last_result = prompts.result_text(self.table, self.seat, getattr(self, "_burned", None))
