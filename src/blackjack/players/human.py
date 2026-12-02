"""A person at the table. The server resolves the pending answer when the browser sends one."""

import asyncio

from .base import Player


class HumanPlayer(Player):
    kind = "human"

    def __init__(self, seat, rng=None, **kw):
        super().__init__(seat, rng)
        self.waiting = None       # (request, future) while the table waits for this seat

    async def adecide(self, req) -> str:
        fut = asyncio.get_running_loop().create_future()
        self.waiting = (req, fut)
        try:
            return await fut
        finally:
            self.waiting = None

    def answer(self, choice: str) -> bool:
        """Called by the server. False if nothing is pending or the choice is not legal."""
        if not self.waiting:
            return False
        req, fut = self.waiting
        if choice not in req.legal or fut.done():
            return False
        fut.set_result(choice)
        return True

    def decide(self, req):
        raise RuntimeError("a human seat needs a live session (python -m blackjack.serve)")
