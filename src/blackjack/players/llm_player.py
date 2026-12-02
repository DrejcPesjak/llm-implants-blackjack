"""A language model at the table."""

from __future__ import annotations

import asyncio

from ..llm import prompts
from ..llm.runner import get_runner
from .base import Player, min_bet_choice

FALLBACK = {"play": "stand", "insurance": "no"}


class LLMGroup:
    """All LLM seats of one table. Requests that arrive together become one batch."""

    def __init__(self, runner, max_think=512, max_answer=12):
        self.runner = runner
        self.max_think, self.max_answer = max_think, max_answer
        self.players: dict[int, "LLMPlayer"] = {}
        self.sink = None      # callable(event) for live, unlogged events (streamed thinking)

    async def adecide_many(self, reqs):
        return await asyncio.to_thread(self.decide_many, reqs)

    def decide_many(self, reqs) -> list[str]:
        r = self.runner
        ps = [self.players[q.seat] for q in reqs]
        users = [p.user_text(q) for p, q in zip(ps, reqs)]
        texts = [r.format(p.messages + [{"role": "user", "content": u}], thinking=p.thinking) for p, u in zip(ps, users)]
        stream = None
        if self.sink:
            def stream(row, phase, piece):
                self.sink({"t": "thought_delta", "seat": ps[row].seat, "phase": phase, "text": piece})
        if self.sink:
            for p, q, text in zip(ps, reqs, texts):
                self.sink({"t": "llm_prompt", "seat": p.seat, "kind": q.kind, "prompt": text})
        # rows that think and rows that do not cannot share a template pass
        gens = [None] * len(reqs)
        for flag in (True, False):
            rows = [k for k, p in enumerate(ps) if p.thinking == flag]
            if rows:
                out = r.generate([texts[k] for k in rows], thinking=flag, max_think=self.max_think,
                                 max_answer=self.max_answer, implants=[ps[k].implant for k in rows],
                                 on_text=(lambda row, ph, piece, rows=rows: stream(rows[row], ph, piece)) if stream else None)
                for k, g in zip(rows, out):
                    gens[k] = g
        choices = []
        for k, (p, q, u, g) in enumerate(zip(ps, reqs, users, gens)):
            choice = prompts.parse_choice(g.answer, q.legal)
            fault, retries, raw = None, 0, g.answer
            if choice is None:
                retries = 1
                retry = p.messages + [{"role": "user", "content": u}, {"role": "assistant", "content": g.answer or "..."},
                                      {"role": "user", "content": f"Reply with exactly one of: {', '.join(q.legal)}"}]
                g2 = r.generate([r.format(retry, thinking=False)], thinking=False, max_answer=self.max_answer)[0]
                choice = prompts.parse_choice(g2.answer, q.legal)
                raw = f"{g.answer} || retry: {g2.answer}"
                if choice is None:
                    fault = "unparseable"
                    choice = min_bet_choice(q.legal) if q.kind == "bet" else FALLBACK[q.kind]
            p.last_meta = {"kind": q.kind, "condition": p.condition, "context_span": p.context_span,
                           "prompt": texts[k], "thinking": g.thinking, "answer_raw": raw, "parsed": choice,
                           "fault": fault, "budget_hit": g.budget_hit, "retries": retries, "tokens_in": g.tokens_in,
                           "tokens_out": g.tokens_out, "think_tokens": g.think_tokens,
                           "seconds": round(g.seconds / max(1, sum(1 for x in ps if x.thinking == p.thinking)), 3),
                           "batch": len(reqs), "forced": g.forced,
                           "implant": p.implant.snapshot() if p.implant is not None else None}
            p.commit(u, choice)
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
        self.messages: list[dict] = []
        self.pending = ""                 # text to show before the next request (results, notices)
        self.model_cfg: dict = {}
        self.table = None

    def attach(self, table):
        self.table = table
        if getattr(table, "llm_group", None) is None:
            cfg = self.model_cfg
            table.llm_group = LLMGroup(get_runner(cfg), cfg.get("max_think", 512), cfg.get("max_answer", 12))
        self.group = table.llm_group
        self.group.players[self.seat] = self
        self.system = prompts.system_prompt(table.rules, self.condition)
        self._reset()

    def _reset(self, note=""):
        self.messages = [{"role": "system", "content": self.system}]
        self.pending = note

    # the table as text
    def user_text(self, req) -> str:
        t = self.table
        body = (prompts.bet_text(t, self.seat, req.legal) if req.kind == "bet"
                else prompts.insurance_text(t, self.seat, req) if req.kind == "insurance"
                else prompts.play_text(t, self.seat, req))
        return (self.pending + "\n\n" + body) if self.pending else body

    def commit(self, user: str, choice: str):
        """Keep the exchange in context: what was shown and the final answer, never the thinking."""
        self.messages += [{"role": "user", "content": user}, {"role": "assistant", "content": choice}]
        self.pending = ""

    def on_event(self, ev: dict):
        t = ev["t"]
        if t == "shuffle":
            if ev.get("mid_round"):
                self._reshuffled_mid_round = True
            else:
                self._reset("The cards have just been shuffled.")
                if self.implant is not None:
                    self.implant.reset("shoe")
        elif t == "round_start":
            self._burned = None
            if self.context_span == "round":
                self._reset()
            if self.implant is not None:
                self.implant.reset("round")
        elif t == "burn":
            self._burned = ev["cards"]
        elif t == "round_end":
            text = prompts.result_text(self.table, self.seat, getattr(self, "_burned", None))
            if getattr(self, "_reshuffled_mid_round", False):
                self._reshuffled_mid_round = False
                text += "\nThe cards ran out and were reshuffled during this round."
                if self.context_span == "shoe":
                    self._reset()
            self.pending = (self.pending + "\n\n" + text) if self.pending else text
            self.last_result = text
