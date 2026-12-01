from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Rules:
    """House rules and money. The dealer always peeks for blackjack.

    Defaults were chosen from the rules sweep (runs/sweep/results.md): under them a
    perfect Hi-Lo counter makes about +2.7% against -0.5% for flat basic strategy.
    Any of these can be overridden in the [rules] table of a config file.
    """

    decks: int = 2
    penetration: float = 0.75          # share of the shoe dealt before a reshuffle
    blackjack_payout: float = 1.5      # 3:2
    dealer_hits_soft_17: bool = False
    double_after_split: bool = True
    max_splits: int = 1                # one split per starting hand
    split_aces_one_card: bool = True
    insurance: bool = True
    bet_ladder: tuple[int, ...] = (100, 200, 400, 800, 1600)
    allow_sit_out: bool = True         # if true, 0 is also a legal bet
    starting_bankroll: int = 10_000

    @property
    def min_bet(self) -> int:
        return self.bet_ladder[0]

    @classmethod
    def from_dict(cls, d: dict) -> "Rules":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown rules: {sorted(unknown)}")
        d = dict(d)
        if "bet_ladder" in d:
            d["bet_ladder"] = tuple(sorted(int(b) for b in d["bet_ladder"]))
        return cls(**d)
