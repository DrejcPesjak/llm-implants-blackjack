"""A session: one table, its players, and an event log. Runs live (async) or headless."""

from __future__ import annotations

import asyncio
import json
import random
import time
import tomllib
from pathlib import Path

from .engine import Table
from .players import resolve
from .rules import Rules

ROOT = Path(__file__).resolve().parents[2]


def load_config(path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


class Session:
    def __init__(self, config: dict, log_dir=None, listeners=()):
        self.config = config
        self.rules = Rules.from_dict(config.get("rules", {}))
        self.seed = int(config.get("seed", 0))
        self.listeners = list(listeners)      # callables(event) e.g. a websocket broadcaster
        self.events: list[dict] = []
        self._i = 0
        self._log = None
        self._closed = False
        self.log_dir = None
        seats_cfg = sorted(config.get("seat", []), key=lambda s: s["seat"])
        if not seats_cfg:
            raise ValueError("config has no [[seat]] entries")
        batch = [s["seat"] for s in seats_cfg if s["kind"] == "llm"] if config.get("batch_plays", True) else []
        self.table = Table(self.rules, [s["seat"] for s in seats_cfg], seed=self.seed, emit=self._emit,
                           stacked=config.get("stacked"),   # a fixed card order, for tests and demos
                           batch_first_play=batch if len(batch) > 1 else ())
        self.players = {}
        for s in seats_cfg:
            opts = {k: v for k, v in s.items() if k not in ("seat", "kind")}
            p = resolve(s["kind"])(s["seat"], rng=random.Random(f"{self.seed}/{s['seat']}"), **opts)
            p.model_cfg = {"seed": self.seed, **config.get("model", {})}
            p.attach(self.table)
            if p.group is not None:
                p.group.sink = self.live
            self.players[s["seat"]] = p
        if log_dir is not None:
            self.log_dir = Path(log_dir)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "config.json").write_text(json.dumps(config, indent=2))
            self._log = open(self.log_dir / "events.jsonl", "w")
        self._emit({"t": "session_start", "round": 0, "seed": self.seed, "rules": {**self.rules.__dict__, "bet_ladder": list(self.rules.bet_ladder)},
                    "seats": [{"seat": s["seat"], "kind": s["kind"], **{k: v for k, v in s.items() if k not in ("seat", "kind")}} for s in seats_cfg]})

    def live(self, ev: dict):
        """An event for whoever is watching right now; not logged (streamed thinking). May be called from a worker thread."""
        for fn in self.listeners:
            fn(ev)

    def _emit(self, ev: dict):
        if ev["t"] in ("bet", "insurance", "decision") and hasattr(self, "players"):
            p = self.players.get(ev["seat"])
            if p is not None and p.last_meta:
                ev["llm" if p.kind == "llm" else "meta"] = p.last_meta
                p.last_meta = {}
        ev["i"] = self._i
        self._i += 1
        self.events.append(ev)
        if self._log:
            self._log.write(json.dumps(ev) + "\n")
            if ev["t"] in ("round_end", "session_end"):
                self._log.flush()
        for p in self.players.values() if hasattr(self, "players") else ():
            p.on_event(ev)
        for fn in self.listeners:
            fn(ev)

    async def _answer(self, reqs) -> list[str]:
        """Answer requests that arrived together; grouped players are batched."""
        out: list = [None] * len(reqs)
        groups: dict = {}
        singles = []
        for k, r in enumerate(reqs):
            p = self.players[r.seat]
            if p.group is not None:
                groups.setdefault(id(p.group), (p.group, []))[1].append(k)
            else:
                singles.append(k)

        slow = [r for r in reqs if self.players[r.seat].kind in ("llm", "human")]
        if slow and self.listeners:
            self.live({"t": "asking", "round": self.table.round, "seats": [
                {"seat": r.seat, "player": self.players[r.seat].kind, "kind": r.kind, "legal": list(r.legal),
                 "hand": r.hand_index, "cards": list(r.hand.cards) if r.hand else None} for r in slow]})

        async def one(k):
            p = self.players[reqs[k].seat]
            out[k] = await p.adecide(reqs[k])
            if p.kind != "human":
                p.last_meta = p.explain(reqs[k], out[k])

        async def many(group, ks):
            for k, ch in zip(ks, await group.adecide_many([reqs[k] for k in ks])):
                out[k] = ch

        await asyncio.gather(*(one(k) for k in singles), *(many(g, ks) for g, ks in groups.values()))
        return out

    async def play_round(self) -> bool:
        """Play one round. False when nobody can play any more."""
        if all(s.out for s in self.table.seats.values()):
            return False
        gen = self.table.play_round()
        try:
            reqs = next(gen)
            while True:
                reqs = gen.send(await self._answer(reqs))
        except StopIteration:
            pass
        for n, p in self.players.items():
            if getattr(p, "talk", False) and self.table.seats[n].hands:
                line = await asyncio.to_thread(p.group.talk, p, p.last_result)
                if line:
                    self._emit({"t": "talk", "round": self.table.round, "seat": n, "text": line})
        return True

    async def run(self, rounds: int = 0):
        n = 0
        while (rounds == 0 or n < rounds) and await self.play_round():
            n += 1
        self.close()
        return n

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._emit({"t": "session_end", "round": self.table.round,
                    "bankrolls": {str(s.n): s.bankroll for s in self.table.seats.values()}, "rounds": self.table.round})
        if self._log:
            self._log.close()

    def summary(self) -> str:
        lines = [f"{'seat':>4} {'kind':<8} {'rounds':>7} {'bankroll':>10} {'net':>9} {'edge':>8} {'+/-':>7}"]
        for n, s in self.table.seats.items():
            lines.append(f"{n:>4} {self.players[n].kind:<8} {s.rounds:>7} {s.bankroll:>10} {s.sum_net:>9} "
                         f"{100 * s.edge:>7.2f}% {100 * s.edge_se:>6.2f}%")
        return "\n".join(lines)


def new_log_dir(name: str) -> Path:
    return ROOT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
