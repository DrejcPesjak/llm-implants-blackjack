"""A language model at the table."""

from __future__ import annotations

import asyncio
import time

from ..llm import prompts
from ..llm.runner import get_runner
from .base import Player, min_bet_choice

FALLBACK = {"play": "stand", "insurance": "no"}


def _attempt(mode, prompt, g, choice, valid, batch) -> dict:
    """One call to the model for one decision, as it is logged."""
    return {"mode": mode, "prompt": prompt, "thinking": g.thinking,
            "answer_raw": g.answer if g.answer_exact is None else g.answer_exact,
            "choice": choice, "valid": valid, "think_stop": g.think_stop, "answer_stop": g.answer_stop,
            "tokens_in": g.tokens_in, "tokens_out": g.tokens_out, "think_tokens": g.think_tokens,
            "answer_tokens": g.answer_tokens, "forced": g.forced, "framing": g.framing,
            "batch": batch, "batch_seconds": round(g.seconds, 3)}


class LLMGroup:
    """All LLM seats of one table. Requests that arrive together become one batch."""

    def __init__(self, runner, max_think=512, max_answer=32, force_close=False):
        self.runner = runner
        self.max_think, self.max_answer = max_think, max_answer
        self.force_close = force_close     # old behaviour: close a thought that ran out and take the answer after it
        self.players: dict[int, "LLMPlayer"] = {}
        self.sink = None      # callable(event) for live, unlogged events (streamed thinking)

    async def adecide_many(self, reqs):
        return await asyncio.to_thread(self.decide_many, reqs)

    def decide_many(self, reqs) -> list[str]:
        r = self.runner
        t0 = time.time()
        ps = [self.players[q.seat] for q in reqs]
        msgs = [p.messages(q) for p, q in zip(ps, reqs)]
        texts = [r.format(m, thinking=p.thinking) for p, m in zip(ps, msgs)]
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
                kw = {"close_on_budget": True} if self.force_close else {}
                out = r.generate([texts[k] for k in rows], thinking=flag, max_think=self.max_think,
                                 max_answer=self.max_answer, implants=[ps[k].implant for k in rows],
                                 on_text=(lambda row, ph, piece, rows=rows: stream(rows[row], ph, piece)) if stream else None,
                                 **kw)
                for k, g in zip(rows, out):
                    gens[k], sizes[k] = g, len(rows)

        # first attempt: the whole answer must be one legal option, and the call must have ended by itself
        attempts, choices = [], []
        for k, (p, q, g) in enumerate(zip(ps, reqs, gens)):
            choice = prompts.parse_choice(g.answer, q.legal)
            cut = g.answer_stop != "eos" or (g.think_stop == "thinking_budget_exhausted" and not self.force_close)
            valid = choice is not None and not cut      # a legal-looking answer at the cap may be the start of another
            attempts.append([_attempt("thinking" if p.thinking else "answer_only", texts[k], g, choice, valid, sizes[k])])
            choices.append(choice if valid else None)

        # one fresh answer-only call for the rows that failed: same inputs, nothing of the failed attempt, no implant
        again = [k for k, c in enumerate(choices) if c is None]
        if again:
            retry_texts = [r.format(msgs[k], thinking=False) for k in again]
            out = r.generate(retry_texts, thinking=False, max_answer=self.max_answer)
            for k, text, g in zip(again, retry_texts, out):
                choice = prompts.parse_choice(g.answer, reqs[k].legal)
                valid = choice is not None and g.answer_stop == "eos"
                attempts[k].append(_attempt("answer_only", text, g, choice, valid, len(again)))
                choices[k] = choice if valid else None

        latency = round(time.time() - t0, 3)
        for k, (p, q, g) in enumerate(zip(ps, reqs, gens)):
            tries = attempts[k]
            origin = "first" if tries[0]["valid"] else "retry" if choices[k] is not None else "fallback"
            if choices[k] is None:
                choices[k] = min_bet_choice(q.legal) if q.kind == "bet" else FALLBACK[q.kind]
            p.last_meta = {
                "kind": q.kind, "condition": p.condition, "context_span": p.context_span,
                "prompt": texts[k], "thinking": g.thinking, "answer_raw": tries[0]["answer_raw"],
                "parsed": choices[k],                      # the choice that is executed
                "origin": origin,                          # first | retry | fallback
                "fault": "unparseable" if origin == "fallback" else None,
                "think_stop": g.think_stop, "answer_stop": g.answer_stop,
                "budget_hit": g.budget_hit, "retries": len(tries) - 1,
                "tokens_in": g.tokens_in, "tokens_out": g.tokens_out, "think_tokens": g.think_tokens,
                "answer_tokens": g.answer_tokens,
                "seconds": round(g.seconds / max(1, sizes[k]), 3),     # the first batch's time shared out over its rows
                "latency_seconds": latency,                # from the request to the executed choice, all attempts
                "batch": len(reqs), "forced": g.forced, "attempts": tries,
                "implant": p.implant.snapshot() if p.implant is not None else None}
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
        # the cards this seat has seen, built from the public events: [round, [rank, ...], after a mid-round reshuffle]
        self.rows: list[list] = []
        self.shoe_size = None
        self.shoe_round = 1               # the round the current shoe was first dealt in
        self.reshuffled = False           # ... and whether it was shuffled in the middle of that round
        self.last_result = ""

    def attach(self, table):
        self.table = table
        if getattr(table, "llm_group", None) is None:
            cfg = self.model_cfg
            table.llm_group = LLMGroup(get_runner(cfg), cfg.get("max_think", 512), cfg.get("max_answer", 32),
                                       cfg.get("force_close", False))
        self.group = table.llm_group
        self.group.players[self.seat] = self
        self.system = prompts.system_prompt(table.rules, self.condition)
        self.shoe_size = table.total_cards

    # the table as text: rebuilt for every decision, nothing carried over from earlier prompts
    def user_text(self, req) -> str:
        t = self.table
        seen = prompts.observation_lines([tuple(r) for r in self.rows], self.context_span, t.round,
                                         self.shoe_size, self.shoe_round, self.reshuffled)
        body = (prompts.bet_text(t, self.seat, req.legal) if req.kind == "bet"
                else prompts.insurance_text(t, self.seat, req) if req.kind == "insurance"
                else prompts.play_text(t, self.seat, req))
        return ("\n".join(seen) + "\n\n" + body) if seen else body

    def messages(self, req) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user_text(req)}]

    def _see(self, rnd: int, cards):
        """Each event is delivered once, so every card is added once, however many share a rank."""
        if not self.rows or self.rows[-1][0] != rnd:
            self.rows.append([rnd, [], self.reshuffled and self.shoe_round == rnd])
        self.rows[-1][1].extend(c[0] for c in cards)

    def on_event(self, ev: dict):
        t = ev["t"]
        if t == "shuffle":
            # a shuffle between rounds is announced before the next round starts and still carries the old round number
            mid = bool(ev.get("mid_round"))
            self.rows = []
            self.shoe_size = ev.get("shoe_size", self.shoe_size)
            self.shoe_round, self.reshuffled = (ev["round"] if mid else ev["round"] + 1), mid
            if self.implant is not None and not mid:
                self.implant.reset("shoe")
        elif t == "round_start":
            self._burned = None
            if self.context_span == "round":
                self.rows = []
            if self.implant is not None:
                self.implant.reset("round")
        elif t == "deal":
            if ev.get("face_up") and ev.get("card"):
                self._see(ev["round"], [ev["card"]])
        elif t == "reveal":
            self._see(ev["round"], [ev["card"]])
        elif t == "burn":
            self._burned = ev["cards"]
            self._see(ev["round"], ev["cards"])
        elif t == "round_end":
            self.last_result = prompts.result_text(self.table, self.seat, getattr(self, "_burned", None))
