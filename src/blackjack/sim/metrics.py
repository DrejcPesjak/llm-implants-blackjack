"""Scores every seat of a logged session: money, and whether it behaves like a counter.

    python -m blackjack.sim.metrics runs/<session>
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from math import floor, sqrt
from pathlib import Path

from ..cards import VALUE
from ..players.basic_strategy import basic_play


def load(path) -> list[dict]:
    p = Path(path)
    p = p / "events.jsonl" if p.is_dir() else p
    return [json.loads(line) for line in p.read_text().splitlines()]


def corr(xs, ys) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if not sxx or not syy:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sqrt(sxx * syy)


def compute(events: list[dict]) -> dict:
    """seat -> metrics dict."""
    kinds = {}
    for e in events:
        if e["t"] == "session_start":
            kinds = {s["seat"]: s for s in e["seats"]}
    S = defaultdict(lambda: {"bets": [], "tcs": [], "round_net": defaultdict(int), "ins": [], "plays": 0, "basic": 0,
                             "llm": []})
    for e in events:
        t = e["t"]
        if t == "bet":
            m = S[e["seat"]]
            m["bets"].append(e["amount"])
            m["tcs"].append(e["hidden"]["true_count"])
        elif t == "payout":
            S[e["seat"]]["round_net"][e["round"]] += e["delta"]
        elif t == "insurance":
            S[e["seat"]]["ins"].append((e["taken"], e["hidden"]["true_count"]))
        elif t == "decision" and "cards" in e:      # the very first logs did not record the hand
            m = S[e["seat"]]
            m["plays"] += 1
            m["basic"] += e["choice"] == basic_play(e["cards"], VALUE[e["up"][0]], tuple(e["legal"]))
        if "llm" in e:
            S[e["seat"]]["llm"].append(e["llm"])
    out = {}
    for seat, m in sorted(S.items()):
        played = [(b, tc) for b, tc in zip(m["bets"], m["tcs"]) if b > 0]
        wagered = sum(b for b, _ in played)
        nets = list(m["round_net"].values())
        net = sum(nets)
        n = len(played)
        var = (sum(x * x for x in nets) / n - (net / n) ** 2) if n else 0.0
        buckets = defaultdict(list)
        for b, tc in zip(m["bets"], m["tcs"]):
            buckets[max(-2, min(4, floor(tc)))].append(b)
        r = {"seat": seat, "kind": kinds.get(seat, {}).get("kind", "?"),
             "condition": kinds.get(seat, {}).get("condition"), "context_span": kinds.get(seat, {}).get("context_span"),
             "rounds_offered": len(m["bets"]), "rounds_played": n, "sat_out": len(m["bets"]) - n,
             "wagered": wagered, "net": net,
             "edge_pct": 100 * net / wagered if wagered else None,
             "edge_se_pct": 100 * sqrt(max(0.0, n * var)) / wagered if wagered else None,
             "bet_vs_true_count": corr(m["tcs"], m["bets"]),
             "mean_bet_by_true_count": {k: round(sum(v) / len(v)) for k, v in sorted(buckets.items())},
             "insurance_offered": len(m["ins"]), "insurance_taken": sum(1 for t, _ in m["ins"] if t),
             "insurance_right": sum(1 for t, tc in m["ins"] if t == (tc >= 3)),
             "plays": m["plays"], "basic_agreement_pct": 100 * m["basic"] / m["plays"] if m["plays"] else None}
        if m["llm"]:
            L = m["llm"]
            r.update({"llm_decisions": len(L), "faults": sum(1 for x in L if x["fault"]),
                      "retries": sum(x["retries"] for x in L), "budget_hits": sum(1 for x in L if x["budget_hit"]),
                      "mean_think_tokens": sum(x["think_tokens"] for x in L) / len(L),
                      "mean_seconds": sum(x["seconds"] for x in L) / len(L),
                      "max_tokens_in": max(x["tokens_in"] for x in L)})
            N = [x for x in L if "origin" in x]      # logs written since every attempt is recorded
            if N:
                first = [x["attempts"][0] for x in N]
                r.update({"origin": {k: sum(1 for x in N if x["origin"] == k) for k in ("first", "retry", "fallback")},
                          "think_stops": dict(Counter(a["think_stop"] for a in first)),
                          "answer_stops": dict(Counter(a["answer_stop"] for a in first)),
                          "mean_latency_seconds": sum(x["latency_seconds"] for x in N) / len(N)})
        out[seat] = r
    return out


def report(metrics: dict) -> str:
    f = lambda v, spec="": "-" if v is None else format(v, spec)
    lines = []
    for r in metrics.values():
        tag = r["kind"] + (f" ({r['condition']}, {r['context_span']}-span)" if r["kind"] == "llm" else "")
        lines.append(f"seat {r['seat']}: {tag}")
        lines.append(f"  rounds played {r['rounds_played']} (sat out {r['sat_out']}), wagered {r['wagered']}, net {r['net']:+}, "
                     f"edge {f(r['edge_pct'], '+.1f')}% +/- {f(r['edge_se_pct'], '.1f')}%")
        lines.append(f"  bet vs true count: correlation {f(r['bet_vs_true_count'], '+.2f')}; "
                     f"mean bet by true count {r['mean_bet_by_true_count']}")
        lines.append(f"  insurance: taken {r['insurance_taken']}/{r['insurance_offered']}, right call {r['insurance_right']}/{r['insurance_offered']}; "
                     f"plays matching basic strategy: {f(r['basic_agreement_pct'], '.0f')}% of {r['plays']}")
        if "llm_decisions" in r:
            lines.append(f"  llm: {r['llm_decisions']} decisions, {r['faults']} faults, {r['retries']} retries, "
                         f"{r['budget_hits']} thoughts cut off, {r['mean_think_tokens']:.0f} thinking tokens and "
                         f"{r['mean_seconds']:.1f}s per decision (batch time shared out over its rows), "
                         f"longest context {r['max_tokens_in']} tokens")
            if "origin" in r:
                o = r["origin"]
                lines.append(f"  executed choice came from: first attempt {o['first']}, answer-only retry {o['retry']}, "
                             f"fallback {o['fallback']}; {r['mean_latency_seconds']:.1f}s from request to choice")
                lines.append(f"  first attempts: thinking ended {r['think_stops']}, answer ended {r['answer_stops']}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(compute(load(sys.argv[1]))))
