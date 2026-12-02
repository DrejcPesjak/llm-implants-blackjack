from importlib import import_module

from .base import Player
from .basic_strategy import BasicStrategyPlayer
from .random_player import RandomPlayer
from .reference_counter import ReferenceCounter

# kind -> class, or "module:Class" for kinds that are costly to import (the LLM pulls in torch).
# New kinds of player (human, qlearner, ...) register here.
REGISTRY: dict = {
    "random": RandomPlayer,
    "basic": BasicStrategyPlayer,
    "counter": ReferenceCounter,
    "llm": "blackjack.players.llm_player:LLMPlayer",
    "human": "blackjack.players.human:HumanPlayer",
}


def register(kind: str, cls) -> None:
    REGISTRY[kind] = cls


def resolve(kind: str) -> type[Player]:
    if kind not in REGISTRY:
        raise ValueError(f"unknown player kind {kind!r}; known: {sorted(REGISTRY)}")
    cls = REGISTRY[kind]
    if isinstance(cls, str):
        mod, name = cls.split(":")
        cls = REGISTRY[kind] = getattr(import_module(mod), name)
    return cls
