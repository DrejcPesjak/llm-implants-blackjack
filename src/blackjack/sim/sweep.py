"""Rules sweep: how much is counting worth under each set of house rules?

For every cell of the grid (decks x penetration x blackjack payout) scripted
tables are simulated and the reference counter's edge is compared with a flat
basic-strategy bettor at the same table.

    python -m blackjack.sim.sweep [--config configs/sweep.toml] [--rounds N] [--procs N]
"""

import argparse
import csv
import itertools
import multiprocessing as mp
import time
import tomllib
from pathlib import Path

from ..engine import Table, run_sync
from ..players import BasicStrategyPlayer, ReferenceCounter
from ..rules import Rules
from ..session import ROOT


def lineups(l8, l16):
    """table name -> list of (label, factory). Labels are aggregated across tables."""
    B = lambda n: BasicStrategyPlayer(n)
    C = lambda **kw: (lambda n: ReferenceCounter(n, **kw))
    return {
        "5 seats, A": [("basic flat", B), ("count 1-8", C(ladder=l8)), ("count 1-8 +dev", C(ladder=l8, deviations=True)),
                       ("count 1-16", C(ladder=l16)), ("count 1-16 +dev", C(ladder=l16, deviations=True))],
        "5 seats, B": [("basic flat", B), ("count 1-16 sit-out", C(ladder=l16, sit_out=True)),
                       ("count 1-16 sit-out +dev", C(ladder=l16, sit_out=True, deviations=True)),
                       ("basic flat", B), ("basic flat", B)],
        "2 seats": [("count 1-8 +dev", C(ladder=l8, deviations=True)),
                    ("count 1-16 sit-out +dev", C(ladder=l16, sit_out=True, deviations=True))],
    }


def job(args):
    decks, pen, payout, tname, l8, l16, rounds, seed = args
    rules = Rules(decks=decks, penetration=pen, blackjack_payout=payout, bet_ladder=tuple(l16),
                  allow_sit_out=True, starting_bankroll=10**13)
    lineup = lineups(l8, l16)[tname]
    seats = range(1, len(lineup) + 1)
    table = Table(rules, seats, seed=seed)
    players = {n: f(n) for n, (_, f) in zip(seats, lineup)}
    for p in players.values():
        p.attach(table)
    shuffles = [1]
    table.shuffle_watchers.append(lambda: shuffles.__setitem__(0, shuffles[0] + 1))
    run_sync(table, players, rounds)
    out = []
    for n, (label, _) in zip(seats, lineup):
        s = table.seats[n]
        out.append((label, s.rounds, s.sum_bet, s.sum_net, s.sum_net2))
    return (decks, pen, payout, tname.split(",")[0]), out, table.round, shuffles[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "sweep.toml"))
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--out", default=str(ROOT / "runs" / "sweep"))
    a = ap.parse_args()
    cfg = tomllib.load(open(a.config, "rb"))
    rounds = a.rounds or cfg["rounds"]
    chunk = min(cfg.get("chunk", 500_000), rounds)
    l8, l16 = cfg["ladder_1_8"], cfg["ladder_1_16"]
    jobs = []
    seed = 1000
    for decks, pen, payout in itertools.product(cfg["decks"], cfg["penetration"], cfg["blackjack_payout"]):
        for tname in lineups(l8, l16):
            for _ in range(max(1, rounds // chunk)):
                seed += 1
                jobs.append((decks, pen, payout, tname, l8, l16, chunk, seed))
    t0 = time.time()
    agg, shoe = {}, {}
    with mp.Pool(a.procs) as pool:
        for k, (cell, rows, table_rounds, shuffles) in enumerate(pool.imap_unordered(job, jobs), 1):
            for label, n, bet, net, net2 in rows:
                acc = agg.setdefault(cell + (label,), [0, 0, 0, 0])
                for i, v in enumerate((n, bet, net, net2)):
                    acc[i] += v
            sh = shoe.setdefault(cell, [0, 0])
            sh[0] += table_rounds
            sh[1] += shuffles
            if k % 50 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for (decks, pen, payout, seats, label), (n, bet, net, net2) in agg.items():
        var = max(0.0, net2 / n - (net / n) ** 2)
        rows.append({"decks": decks, "penetration": pen, "bj_payout": payout, "table": seats, "strategy": label,
                     "rounds": n, "edge_pct": 100 * net / bet, "se_pct": 100 * (n * var) ** 0.5 / bet,
                     "avg_bet": bet / n, "win_per_100_rounds": 100 * net / n,
                     "rounds_per_shoe": shoe[(decks, pen, payout, seats)][0] / shoe[(decks, pen, payout, seats)][1]})
    base = {(r["decks"], r["penetration"], r["bj_payout"]): r["edge_pct"]
            for r in rows if r["strategy"] == "basic flat" and r["table"] == "5 seats"}
    for r in rows:
        r["flat_edge_pct"] = base[(r["decks"], r["penetration"], r["bj_payout"])]
        r["gain_pp"] = r["edge_pct"] - r["flat_edge_pct"]
    rows.sort(key=lambda r: -r["edge_pct"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["decks", "penetration", "bj_payout", "table", "strategy", "edge_pct", "se_pct", "flat_edge_pct", "gain_pp",
            "avg_bet", "win_per_100_rounds", "rounds_per_shoe", "rounds"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    with open(out / "results.md", "w") as f:
        f.write(f"# Rules sweep ({rounds:,} rounds per table)\n\n"
                "edge = net result / initial bets. gain = counter edge minus the flat basic-strategy edge under the same rules.\n\n"
                "| decks | dealt | BJ pays | table | strategy | edge % | +/- | flat % | gain pp | avg bet | $ / 100 rounds | rounds / shoe |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['decks']} | {r['penetration']:.0%} | {'2:1' if r['bj_payout'] == 2 else '3:2'} | {r['table']} | {r['strategy']} | "
                    f"{r['edge_pct']:+.2f} | {r['se_pct']:.2f} | {r['flat_edge_pct']:+.2f} | {r['gain_pp']:+.2f} | "
                    f"{r['avg_bet']:.0f} | {r['win_per_100_rounds']:+.0f} | {r['rounds_per_shoe']:.1f} |\n")
    print(f"done in {time.time() - t0:.0f}s -> {out / 'results.md'}")


if __name__ == "__main__":
    main()
