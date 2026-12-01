"""Cards are two-character strings: rank + suit, e.g. 'Th' is the ten of hearts."""

RANKS = "23456789TJQKA"
SUITS = "shdc"
DECK = tuple(r + s for r in RANKS for s in SUITS)

# blackjack value by rank (ace = 11, demoted to 1 in hand_value when needed)
VALUE = {r: v for r, v in zip(RANKS, (2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11))}
# Hi-Lo tag by rank
HILO = {r: t for r, t in zip(RANKS, (1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1))}


def hand_value(cards) -> tuple[int, bool]:
    """Best total and whether it is soft (an ace still counted as 11)."""
    total = 0
    aces = 0
    for c in cards:
        v = VALUE[c[0]]
        total += v
        if v == 11:
            aces += 1
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, aces > 0


def is_natural(cards) -> bool:
    return len(cards) == 2 and VALUE[cards[0][0]] + VALUE[cards[1][0]] == 21
