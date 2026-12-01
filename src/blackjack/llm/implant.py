"""The seam an implant plugs into. Nothing in this stage implements it.

An implant is a small hand-built network attached to the host model. The runner
calls it at three points:

* `on_residual` for every position the host computes, with the residual stream
  after block `layer`. Returning a tensor of the same shape overwrites the
  residual there (a suggestion); returning None leaves it alone.
* `force_token` before every generated token. Returning a token id replaces the
  host's own choice (a forced token); returning None lets the host sample.
* `snapshot` whenever a decision is logged, for the Inspector.

One implant object belongs to one seat and lives for the whole session, so
whatever it keeps on itself (for card counting: the running count) is the
implant state carried from round to round.
"""

from __future__ import annotations

from typing import Literal, Protocol

Phase = Literal["prompt", "thinking", "answer"]


class Implant(Protocol):
    layer: int   # index of the block whose output is read and written

    def reset(self, scope: Literal["session", "shoe", "round"]) -> None: ...

    def on_residual(self, resid, token_ids, phase: Phase):
        """resid: [positions, d_model] for this seat's row only; token_ids: [positions]."""

    def force_token(self, phase: Phase, generated_ids: list[int]) -> int | None: ...

    def snapshot(self) -> dict: ...
