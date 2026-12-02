"""What every player at the table implements.

Scripted players only need `decide`. Players that take real time (LLM, human)
override `adecide`. A player may belong to a `group` (an object with
`adecide_many(requests)`), in which case requests that arrive together are
answered in one batch: this is how several LLM seats share one model.
"""

from __future__ import annotations


class Player:
    kind = "player"
    group = None

    def __init__(self, seat: int, rng=None, **_):
        self.seat = seat
        self.rng = rng
        self.last_meta: dict = {}

    def attach(self, table) -> None:
        """Called once when seated; register card / shuffle watchers here if needed."""

    def decide(self, req) -> str:
        raise NotImplementedError

    async def adecide(self, req) -> str:
        return self.decide(req)

    def explain(self, req, choice: str) -> dict:
        """Why this choice, for the Inspector (only asked for in logged / live sessions)."""
        return {}

    def on_event(self, event: dict) -> None:
        """Every public table event (only called in logged / live sessions)."""


def min_bet_choice(legal) -> str:
    """Smallest real bet among the legal options."""
    return legal[1] if legal[0] == "0" and len(legal) > 1 else legal[0]
