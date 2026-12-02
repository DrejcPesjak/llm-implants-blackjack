from .base import Player, min_bet_choice


class RandomPlayer(Player):
    """Minimum bet, then any legal play at random. The floor every result is compared against."""

    kind = "random"

    def decide(self, req) -> str:
        if req.kind == "bet":
            return min_bet_choice(req.legal)
        return self.rng.choice(req.legal)

    def explain(self, req, choice) -> dict:
        return {"rule": f"picked at random from {', '.join(req.legal)} -> {choice}"}
