"""Analyses a logged session: a written report and plots, saved next to the log.

    python -m blackjack.sim.analyze runs/<session> [runs/<another> ...]

writes runs/<session>/analysis/report.md and a handful of PNG plots. Works on old logs too
(those without per-attempt records): what cannot be known from them is left out.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from math import floor
from pathlib import Path

from ..cards import VALUE
from ..players.basic_strategy import basic_play
from . import metrics

# ---------- colours (the dataviz reference palette, light surface; checked for colour-blind separation) ----------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]      # fixed order: seat 1..5, or finished / cut off
FINISHED, CUT = SERIES[0], SERIES[1]
KIND_OF = {"bet": "bet", "decision": "play", "insurance": "insurance"}


# ---------- reading the log ----------
def norm(m: dict) -> dict:
    """One LLM decision, in the same shape whether the log is old or new."""
    cut = bool(m.get("budget_hit"))
    origin = m.get("origin") or ("fallback" if m.get("fault") else "retry" if m.get("retries") else "first")
    stop = m.get("think_stop") or ("thinking_budget_exhausted" if cut else "natural_close" if m.get("think_tokens") else "disabled")
    last_user = m.get("prompt", "").rsplit("<|im_start|>user", 1)[-1]
    seen = re.findall(r"^Cards seen: (\d+) of \d+$", last_user, re.M)          # conversational prompts (bets only)
    listed = seen[-1:] or re.findall(r"\((\d+) cards?\): ", last_user)          # one-prompt-per-decision logs
    new_prompt = bool(seen) or "CURRENT DECISION" in m.get("prompt", "")
    return {**m, "cut": cut, "origin": origin, "think_stop": stop,
            "answer_stop": m.get("answer_stop"), "has_attempts": "attempts" in m,
            "cards_listed": sum(map(int, listed)) if new_prompt and (listed or "CURRENT DECISION" in last_user) else None,
            "latency": m.get("latency_seconds", m.get("seconds"))}


def repeats(thinking: str) -> int:
    """How often the most repeated long sentence of a thought occurs."""
    s = [x.strip() for x in re.split(r"(?<=[.?!])\s+", thinking or "") if len(x.strip()) > 30]
    return max(Counter(s).values()) if s else 0


def reference_bet(tc: float, ladder, sit_out: bool) -> int:
    if sit_out and tc <= -1:
        return 0
    return ladder[max(0, min(len(ladder) - 1, floor(tc) - 1))]


class Run:
    def __init__(self, path):
        self.path = Path(path)
        self.events = metrics.load(self.path)
        start = next(e for e in self.events if e["t"] == "session_start")
        self.rules = start["rules"]
        self.seed = start.get("seed")
        self.seats = {s["seat"]: s for s in start["seats"]}
        self.ladder = list(self.rules["bet_ladder"])
        self.sit_out = self.rules.get("allow_sit_out", True)
        self.metrics = metrics.compute(self.events)
        self.rounds = max((e["round"] for e in self.events), default=0)
        self.shuffle_rounds = [e["round"] + (0 if e.get("mid_round") else 1) for e in self.events if e["t"] == "shuffle"]
        # every decision of every seat, in order
        self.decisions = defaultdict(list)
        for e in self.events:
            if e["t"] not in KIND_OF:
                continue
            d = {"round": e["round"], "kind": KIND_OF[e["t"]], "event": e, "llm": norm(e["llm"]) if "llm" in e else None}
            if e["t"] == "bet":
                d["choice"], d["tc"] = str(e["amount"]), e["hidden"]["true_count"]
                d["right"] = e["amount"] == reference_bet(d["tc"], self.ladder, self.sit_out)
            elif e["t"] == "insurance":
                d["choice"], d["tc"] = "yes" if e["taken"] else "no", e["hidden"]["true_count"]
                d["right"] = e["taken"] == (d["tc"] >= 3)
            else:
                d["choice"] = e["choice"]
                # the very first logs did not record the hand: such plays cannot be scored
                d["right"] = (e["choice"] == basic_play(e["cards"], VALUE[e["up"][0]], tuple(e["legal"]))) if "cards" in e else None
            self.decisions[e["seat"]].append(d)
        self.llm_seats = [n for n in sorted(self.decisions) if any(d["llm"] for d in self.decisions[n])]

    def name(self, seat) -> str:
        s = self.seats.get(seat, {})
        tag = s.get("kind", "?")
        if tag == "llm":
            tag = f"llm, {s.get('condition', 'plain')}, {s.get('context_span', 'round')}-span" + ("" if s.get("thinking", True) else ", no thinking")
        return f"seat {seat} ({tag})"

    def net_by_round(self) -> dict:
        start = self.rules["starting_bankroll"]
        out = defaultdict(lambda: ([0], [0]))
        for e in self.events:
            if e["t"] == "round_end":
                for n, b in e["bankrolls"].items():
                    out[int(n)][0].append(e["round"])
                    out[int(n)][1].append(b - start)
        return out


# ---------- the written report ----------
def table(head, rows) -> list[str]:
    return ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |",
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def pct(a, b) -> str:
    return f"{a} of {b} ({100 * a / b:.0f}%)" if b else "-"


def fmt(v, spec="") -> str:
    return "-" if v is None else format(v, spec)


def order(choices) -> list[str]:
    plays = ["hit", "stand", "double", "split", "yes", "no"]
    return sorted(choices, key=lambda c: (0, int(c)) if c.isdigit() else (1, plays.index(c) if c in plays else 99))


def report(run: Run, plots: list[str]) -> str:
    r = run.rules
    L = [f"# Analysis of {run.path.name}", "",
         f"{run.rounds} rounds, seed {run.seed}. {r['decks']} decks, {round(100 * r['penetration'])}% dealt before the shuffle, "
         f"bets {', '.join(map(str, run.ladder))}{' (0 allowed)' if run.sit_out else ''}, {len(run.shuffle_rounds)} shoes.",
         "", "\"Right\" below means: a bet equal to the reference counter's for the true count, a play equal to basic "
         "strategy, insurance taken exactly when the true count is +3 or more.", ""]

    L += ["## Seats", ""]
    rows = []
    for n, m in run.metrics.items():
        ds = run.decisions[n]
        plays = [d for d in ds if d["kind"] == "play"]
        bets = [d for d in ds if d["kind"] == "bet"]
        rows.append([run.name(n), m["rounds_played"], m["sat_out"], m["wagered"], f"{m['net']:+}",
                     fmt(m["edge_pct"], "+.1f") + "%" if m["edge_pct"] is not None else "-",
                     fmt(m["bet_vs_true_count"], "+.2f"), pct(sum(d["right"] for d in bets), len(bets)),
                     pct(sum(d["right"] for d in plays if d["right"] is not None), sum(d["right"] is not None for d in plays))])
    L += table(["seat", "rounds played", "sat out", "wagered", "net", "edge", "bet vs true count", "bets right", "plays right"], rows)
    L += ["Money over a few dozen rounds is noise; the correlation and the two \"right\" columns are the behaviour.", ""]

    L += ["## Bets against the true count", "", "Mean bet (and number of bets) by true count, rounded down and clipped to -3 .. +5.", ""]
    buckets = list(range(-3, 6))
    rows = [["reference"] + [reference_bet(b, run.ladder, run.sit_out) for b in buckets]]
    for n in sorted(run.decisions):
        by = defaultdict(list)
        for d in run.decisions[n]:
            if d["kind"] == "bet":
                by[max(-3, min(5, floor(d["tc"])))].append(int(d["choice"]))
        rows.append([run.name(n)] + [f"{sum(by[b]) / len(by[b]):.0f} ({len(by[b])})" if by[b] else "" for b in buckets])
    L += table(["true count"] + [f"{b:+d}" if b else "0" for b in buckets], rows)

    L += ["## How often each choice was made", ""]
    for kind in ("bet", "play", "insurance"):
        seen = order({d["choice"] for ds in run.decisions.values() for d in ds if d["kind"] == kind})
        if not seen:
            continue
        rows = []
        for n in sorted(run.decisions):
            c = Counter(d["choice"] for d in run.decisions[n] if d["kind"] == kind)
            rows.append([run.name(n)] + [c.get(x, "") for x in seen] + [sum(c.values())])
        L += [f"**{kind}**", "", *table(["seat"] + seen + ["total"], rows)]

    for n in run.llm_seats:
        ds = [d for d in run.decisions[n] if d["llm"]]
        M = [d["llm"] for d in ds]
        new = M[0]["has_attempts"]
        cut = [d for d in ds if d["llm"]["cut"]]
        fin = [d for d in ds if not d["llm"]["cut"]]
        L += [f"## {run.name(n)}: the model's calls", "",
              f"- {len(ds)} decisions; thinking cut off at the budget on **{pct(len(cut), len(ds))}**.",
              f"- Thinking tokens: mean {sum(m['think_tokens'] for m in M) / len(M):.0f}, "
              f"finished thoughts {fmt(sum(d['llm']['think_tokens'] for d in fin) / len(fin) if fin else None, '.0f')}, "
              f"longest prompt {max(m['tokens_in'] for m in M)} tokens.",
              f"- Seconds per decision: mean {sum(m['latency'] for m in M) / len(M):.1f}, longest {max(m['latency'] for m in M):.1f}"
              + ("" if new else " (batch time shared out over its rows)") + ".",
              f"- Thoughts repeating one long sentence 3 times or more: {pct(sum(repeats(m['thinking']) >= 3 for m in M), len(M))}"
              f" (worst: {max(repeats(m['thinking']) for m in M)} times).", ""]

        L += ["**How the first call ended, by kind of decision**", ""]
        rows = []
        for kind in ("bet", "play", "insurance"):
            K = [d for d in ds if d["kind"] == kind]
            if K:
                c = Counter(d["llm"]["think_stop"] for d in K)
                o = Counter(d["llm"]["origin"] for d in K)
                rows.append([kind, len(K), c.get("natural_close", 0), c.get("thinking_budget_exhausted", 0),
                             sum(v for k, v in c.items() if k not in ("natural_close", "thinking_budget_exhausted")),
                             o.get("first", 0), o.get("retry", 0), o.get("fallback", 0)])
        L += table(["kind", "decisions", "thought finished", "thought cut off", "other (no thought)",
                    "choice from first call", "from retry", "from fallback"], rows)
        if new:
            a = Counter(m["attempts"][0]["answer_stop"] for m in M)
            L += ["First-call answers ended: " + ", ".join(f"{k} {v}" for k, v in a.most_common()) + ".", ""]
        else:
            L += ["(Old log: a cut-off thought was closed by the runner and the model answered out of it, so a choice "
                  "\"from first call\" can still follow a cut-off thought.)", ""]

        L += ["**What was chosen when the thought finished, and when it was cut off**", ""]
        for kind in ("bet", "play", "insurance"):
            K = [d for d in ds if d["kind"] == kind]
            if not K:
                continue
            seen = order({d["choice"] for d in K})
            rows = []
            for label, G in (("thought finished", [d for d in K if not d["llm"]["cut"]]), ("thought cut off", [d for d in K if d["llm"]["cut"]])):
                c = Counter(d["choice"] for d in G)
                rows.append([label] + [c.get(x, "") for x in seen] + [len(G), pct(sum(bool(d["right"]) for d in G), len(G))])
            L += [f"*{kind}*", "", *table([""] + seen + ["total", "right"], rows)]

        L += ["**Right choices by where the choice came from**", ""]
        rows = []
        for o in ("first", "retry", "fallback"):
            G = [d for d in ds if d["llm"]["origin"] == o]
            if G:
                rows.append([o] + [pct(sum(bool(d["right"]) for d in G if d["kind"] == k), sum(1 for d in G if d["kind"] == k))
                                   for k in ("bet", "play", "insurance")])
        L += table(["choice from", "bets right", "plays right", "insurance right"], rows)

        C = [d for d in ds if d["llm"].get("stated_count") is not None and d["llm"].get("running_count") is not None]
        if C:
            L += ["**The running count the model wrote in its answer line, against the real one**", ""]
            rows = []
            for kind in ("bet", "play", "insurance", "all"):
                K = [d for d in ds if kind in ("all", d["kind"])]
                G = [d for d in C if kind in ("all", d["kind"])]
                if K:
                    err = [abs(d["llm"]["stated_count"] - d["llm"]["running_count"]) for d in G]
                    rows.append([kind, len(K), pct(len(G), len(K)), pct(sum(e == 0 for e in err), len(G)),
                                 pct(sum(e <= 1 for e in err), len(G)), f"{sum(err) / len(err):.1f}" if err else "-",
                                 max(err) if err else "-"])
            L += table(["kind", "decisions", "wrote a count", "exactly right", "within 1", "mean error", "largest error"], rows)
            fin_c = [d for d in C if not d["llm"]["cut"]]
            cut_c = [d for d in C if d["llm"]["cut"]]
            L += [f"Exactly right when the thought finished: {pct(sum(d['llm']['stated_count'] == d['llm']['running_count'] for d in fin_c), len(fin_c))}; "
                  f"when it was cut off: {pct(sum(d['llm']['stated_count'] == d['llm']['running_count'] for d in cut_c), len(cut_c))}.", ""]

        P = [d["llm"] for d in ds if d["llm"].get("stated_before") is not None and d["llm"].get("cards_change") is not None]
        if P:
            ok = lambda f: pct(sum(1 for m in P if f(m)), len(P))
            L += ["**The three parts of \"Count <before> <change> = <now>\"**", "",
                  f"- lines in that form: {pct(len(P), len(ds))}",
                  f"- <before> is the count of its own previous answer: {ok(lambda m: m['stated_before'] == m['prev_stated'])}",
                  f"- <change> is right for the cards the message listed: {ok(lambda m: m['stated_change'] == m['cards_change'])}",
                  f"- the addition is right: {ok(lambda m: m['stated_before'] + m['stated_change'] == m['stated_count'])}",
                  f"- <now> is the real running count: {ok(lambda m: m['stated_count'] == m['running_count'])}", ""]

        other = {"bet": ("hit", "stand", "double", "split", "yes", "no"), "play": ("yes", "no"), "insurance": ("hit", "stand", "double", "split")}
        wrong = []
        for d in ds:
            b = re.search(r"\[([^\[\]]*)\]", str(d["llm"].get("answer_raw", "")))
            inside = b.group(1).strip().lower() if b else ""
            if inside in other[d["kind"]] or (d["kind"] != "bet" and inside.isdigit()):
                wrong.append(d)
        said_user = sum("the user" in (d["llm"].get("thinking") or "").lower() for d in ds)
        L += [f"- Answers to the wrong kind of request (a bet for a play, a play for a bet): {pct(len(wrong), len(ds))}"
              + (" (rounds " + ", ".join(str(d["round"]) for d in wrong[:8]) + ")" if wrong else ""),
              f"- Thoughts that talk about \"the user\" instead of thinking as the player: {pct(said_user, len(ds))}", ""]

        bets = [d for d in ds if d["kind"] == "bet" and d["llm"]["cards_listed"] is not None]
        if bets:
            L += ["**Bets: did the thought finish, by how many cards had been seen in the shoe**", ""]
            rows = []
            for lo, hi in CARD_BINS:
                G = [d for d in bets if lo <= d["llm"]["cards_listed"] <= hi]
                if G:
                    F = [d for d in G if not d["llm"]["cut"]]
                    rows.append([card_label(lo, hi), len(G), pct(len(F), len(G)), pct(sum(d["right"] for d in F), len(F))])
            L += table(["cards listed", "bets", "thought finished", "of those, right"], rows)

        bad = [(d, a) for d in ds for a in (d["llm"].get("attempts") or [])[:1] if not a["valid"] and a["answer_raw"].strip()]
        retry_bad = [(d, a) for d in ds for a in (d["llm"].get("attempts") or [])[1:] if not a["valid"]]
        if bad or retry_bad:
            L += ["**Answers that were not accepted**", ""]
            L += [f"- round {d['round']} {d['kind']}, {('first call' if a is d['llm']['attempts'][0] else 'retry')} "
                  f"({a['answer_stop']}): `{a['answer_raw'].strip()[:90]}`" for d, a in (bad + retry_bad)[:12]]
            if len(bad) + len(retry_bad) > 12:
                L.append(f"- ... and {len(bad) + len(retry_bad) - 12} more")
            L.append("")
        elif not new:
            odd = [d for d in ds if d["llm"]["retries"]]
            if odd:
                L += ["**Raw answers of decisions that needed a retry** (first 12)", ""]
                L += [f"- round {d['round']} {d['kind']}: `{str(d['llm'].get('answer_raw', ''))[:110]}`" for d in odd[:12]]
                L.append("")

    if plots:
        L += ["## Plots", "", *(f"![{p}]({p})\n" for p in plots)]
    return "\n".join(L)


CARD_BINS = [(0, 0), (1, 15), (16, 30), (31, 45), (46, 60), (61, 10**6)]


def card_label(lo, hi) -> str:
    return "0 (fresh shoe)" if hi == 0 else f"{lo}+" if hi > 10**5 else f"{lo}-{hi}"


# ---------- plots ----------
def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 130,
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2})


def _split(points):
    return [p for p in points if not p["llm"]["cut"]], [p for p in points if p["llm"]["cut"]]


def _marks(ax, xs, ys, cut: bool, label):
    """Finished thoughts are filled circles, cut-off ones crosses: shape as well as colour."""
    if cut:
        ax.scatter(xs, ys, s=42, marker="X", color=CUT, edgecolors="white", linewidths=0.8, label=label, zorder=3)
    else:
        ax.scatter(xs, ys, s=42, marker="o", color=FINISHED, edgecolors="white", linewidths=0.8, label=label, zorder=3)


def _legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="upper right", ncol=len(h), bbox_to_anchor=(0.99, 0.995))


def plot_bets(run: Run, plt, out) -> str | None:
    seats = [n for n in sorted(run.decisions)
             if n in run.llm_seats or len({d["choice"] for d in run.decisions[n] if d["kind"] == "bet"}) > 1]
    if not seats:
        return None
    fig, axes = plt.subplots(1, len(seats), figsize=(3.6 * len(seats) + 0.6, 3.6), sharey=True, squeeze=False)
    top = run.ladder[-1]
    grid = [x / 20 for x in range(-120, 121)]
    for ax, n in zip(axes[0], seats):
        bets = [d for d in run.decisions[n] if d["kind"] == "bet"]
        clip = lambda tc: max(-6, min(6, tc))
        ax.plot(grid, [reference_bet(x, run.ladder, run.sit_out) for x in grid], color=AXIS, linewidth=2, drawstyle="steps-post",
                label="reference counter", zorder=1)
        if n in run.llm_seats:
            fin, cut = _split(bets)
            _marks(ax, [clip(d["tc"]) for d in fin], [int(d["choice"]) for d in fin], False, "thought finished")
            _marks(ax, [clip(d["tc"]) for d in cut], [int(d["choice"]) for d in cut], True, "thought cut off")
        else:
            ax.scatter([clip(d["tc"]) for d in bets], [int(d["choice"]) for d in bets], s=42, color=INK2, edgecolors="white",
                       linewidths=0.8, label="scripted player", zorder=3)
        c = run.metrics[n]["bet_vs_true_count"]
        ax.set_title(f"{run.name(n)}\ncorrelation {fmt(c, '+.2f')}, {len(bets)} bets", fontsize=9)
        ax.set_xlabel("true count when the bet was placed")
        ax.set_xlim(-6.4, 6.4)
        ax.set_yticks([0] + run.ladder)
        ax.set_ylim(-0.06 * top, 1.08 * top)
    axes[0][0].set_ylabel("bet")
    handles, labels = {}, {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Bets against the true count", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    return _save(fig, plt, out, "bets_vs_true_count.png")


def plot_choices(run: Run, plt, out) -> str | None:
    """For every LLM seat and kind of decision: what was chosen, split by whether the thought finished."""
    if not run.llm_seats:
        return None
    kinds = [k for k in ("bet", "play", "insurance") if any(d["kind"] == k for n in run.llm_seats for d in run.decisions[n])]
    fig, axes = plt.subplots(len(run.llm_seats), len(kinds), figsize=(3.7 * len(kinds) + 0.8, 2.5 * len(run.llm_seats) + 0.9), squeeze=False)
    for row, n in zip(axes, run.llm_seats):
        for ax, kind in zip(row, kinds):
            K = [d for d in run.decisions[n] if d["kind"] == kind and d["llm"]]
            seen = order({d["choice"] for d in K})
            fin, cut = _split(K)
            cf, cc = Counter(d["choice"] for d in fin), Counter(d["choice"] for d in cut)
            w = 0.38
            for i, x in enumerate(seen):
                for off, c, color, lab in ((-w / 2 - 0.01, cf, FINISHED, "thought finished"), (w / 2 + 0.01, cc, CUT, "thought cut off")):
                    if c.get(x):
                        ax.bar(i + off, c[x], w, color=color, label=lab if i == 0 or lab not in ax.get_legend_handles_labels()[1] else None)
                        ax.text(i + off, c[x], str(c[x]), ha="center", va="bottom", fontsize=8, color=INK)
            ax.set_xticks(range(len(seen)), seen)
            ax.set_xlim(-0.6, max(len(seen), 1) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.margins(y=0.18)
            ax.set_title(f"{run.name(n)}: {kind}" if ax is row[0] else kind, fontsize=9)
            ax.yaxis.get_major_locator().set_params(integer=True)
        row[0].set_ylabel("decisions")
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("What was chosen, by whether the thought finished", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    return _save(fig, plt, out, "choices_by_thought.png")


def plot_thinking(run: Run, plt, out) -> str | None:
    """Thinking tokens of every decision in order, with the shuffles marked."""
    if not run.llm_seats:
        return None
    fig, axes = plt.subplots(len(run.llm_seats), 1, figsize=(9.5, 2.3 * len(run.llm_seats) + 0.9), sharex=True, squeeze=False)
    for ax, n in zip(axes[:, 0], run.llm_seats):
        ds = [d for d in run.decisions[n] if d["llm"]]
        # a decision's place on the axis: its round, spread out over the round's width
        per = Counter(d["round"] for d in ds)
        seen, xs = Counter(), []
        for d in ds:
            xs.append(d["round"] + seen[d["round"]] / (per[d["round"]] + 1))
            seen[d["round"]] += 1
        for r in run.shuffle_rounds:
            ax.axvline(r - 0.12, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        for cut in (False, True):
            idx = [i for i, d in enumerate(ds) if d["llm"]["cut"] == cut]
            _marks(ax, [xs[i] for i in idx], [ds[i]["llm"]["think_tokens"] for i in idx], cut, "thought cut off" if cut else "thought finished")
        ncut = sum(d["llm"]["cut"] for d in ds)
        ax.set_title(f"{run.name(n)}: {ncut} of {len(ds)} thoughts cut off", fontsize=9)
        ax.set_ylabel("thinking tokens")
        ax.set_ylim(0, 1.1 * max([d["llm"]["think_tokens"] for d in ds] + [1]))
    axes[-1, 0].set_xlabel("round (dashed lines: a new shoe starts)")
    _legend(fig, axes[0, 0])
    fig.suptitle("Thinking tokens per decision", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, plt, out, "thinking_tokens.png")


def plot_cards(run: Run, plt, out) -> str | None:
    """Share of thoughts that finished, by how many cards the prompt listed (new prompts only)."""
    seats = [n for n in run.llm_seats if any(d["llm"] and d["llm"]["cards_listed"] is not None for d in run.decisions[n])]
    if not seats:
        return None
    fig, axes = plt.subplots(1, len(seats), figsize=(4.2 * len(seats) + 0.5, 3.3), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], seats):
        ds = [d for d in run.decisions[n] if d["llm"] and d["llm"]["cards_listed"] is not None]
        labels, shares, counts = [], [], []
        for lo, hi in CARD_BINS:
            G = [d for d in ds if lo <= d["llm"]["cards_listed"] <= hi]
            if G:
                labels.append("0" if hi == 0 else card_label(lo, hi))
                shares.append(100 * sum(not d["llm"]["cut"] for d in G) / len(G))
                counts.append(len(G))
        ax.bar(range(len(labels)), shares, 0.62, color=FINISHED)
        for i, (s, c) in enumerate(zip(shares, counts)):
            ax.text(i, s + 2, f"{s:.0f}%\nof {c}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, 125)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)
        ax.set_title(run.name(n), fontsize=9)
        ax.set_xlabel("cards seen in the shoe")
    axes[0][0].set_ylabel("thoughts that finished (%)")
    fig.suptitle("Finished thoughts, by how many cards had been seen in the shoe", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, plt, out, "finished_by_cards_listed.png")


def plot_count(run: Run, plt, out) -> str | None:
    """The running count the model wrote in each answer line against the real one, decision by decision."""
    seats = [n for n in run.llm_seats if any(d["llm"] and d["llm"].get("stated_count") is not None for d in run.decisions[n])]
    if not seats:
        return None
    fig, axes = plt.subplots(len(seats), 1, figsize=(9.5, 2.6 * len(seats) + 0.9), sharex=True, squeeze=False)
    for ax, n in zip(axes[:, 0], seats):
        ds = [d for d in run.decisions[n] if d["llm"] and d["llm"].get("running_count") is not None]
        per, seen, xs = Counter(d["round"] for d in ds), Counter(), []
        for d in ds:
            xs.append(d["round"] + seen[d["round"]] / (per[d["round"]] + 1))
            seen[d["round"]] += 1
        for r in run.shuffle_rounds:
            ax.axvline(r - 0.12, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.plot(xs, [d["llm"]["running_count"] for d in ds], color=INK2, linewidth=2, drawstyle="steps-post",
                label="real running count", zorder=2)
        for cut in (False, True):
            idx = [i for i, d in enumerate(ds) if d["llm"]["cut"] == cut and d["llm"].get("stated_count") is not None]
            _marks(ax, [xs[i] for i in idx], [ds[i]["llm"]["stated_count"] for i in idx], cut,
                   "model's count, thought cut off" if cut else "model's count, thought finished")
        G = [d for d in ds if d["llm"].get("stated_count") is not None]
        right = sum(d["llm"]["stated_count"] == d["llm"]["running_count"] for d in G)
        ax.set_title(f"{run.name(n)}: {right} of {len(G)} written counts exactly right ({len(ds) - len(G)} answers without a count)", fontsize=9)
        ax.set_ylabel("running count")
    axes[-1, 0].set_xlabel("round (dashed lines: a new shoe starts)")
    _legend(fig, axes[0, 0])
    fig.suptitle("The count the model keeps", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, plt, out, "count_tracking.png")


def plot_net(run: Run, plt, out) -> str | None:
    nets = run.net_by_round()
    if not nets:
        return None
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    for r in run.shuffle_rounds:
        ax.axvline(r - 0.5, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    ends = []
    for k, n in enumerate(sorted(nets)):
        xs, ys = nets[n]
        color = SERIES[(n - 1) % len(SERIES)] if len(nets) <= len(SERIES) else SERIES[k % len(SERIES)]
        ax.plot(xs, ys, color=color, label=run.name(n), zorder=3)
        ends.append((ys[-1], xs[-1], n))
    # the seat number at the end of every line, pushed apart where lines end close together
    span = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.055
    last = None
    for y, x, n in sorted(ends):
        y2 = y if last is None or y - last >= span else last + span
        ax.text(x + 0.3, y2, f"{n}", va="center", fontsize=8, color=INK)
        last = y2
    ax.set_xlabel("round (dashed lines: a new shoe starts)")
    ax.set_ylabel("net since the start")
    ax.set_xlim(0, run.rounds + 1.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.suptitle("Money won or lost", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, plt, out, "net_by_round.png")


def _save(fig, plt, out, name) -> str:
    fig.savefig(out / name, bbox_inches="tight")
    plt.close(fig)
    return name


def analyze(path) -> Path:
    run = Run(path)
    out = run.path / "analysis" if run.path.is_dir() else run.path.parent / "analysis"
    out.mkdir(exist_ok=True)
    plots = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: writing the report without plots", file=sys.stderr)
    else:
        _style(plt)
        plots = [p for p in (f(run, plt, out) for f in (plot_bets, plot_count, plot_choices, plot_thinking, plot_cards, plot_net)) if p]
    (out / "report.md").write_text(report(run, plots))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        try:
            print(f"{arg}: analysis written to {analyze(arg)}")
        except KeyError as err:      # a log from before the event format settled (the first day's scripted runs)
            print(f"{arg}: skipped, the log has no {err} field (too old a format)", file=sys.stderr)
