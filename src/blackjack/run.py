"""Headless session: python -m blackjack.run --config configs/default.toml --rounds 500"""

import argparse
import asyncio
import tomllib

from .session import Session, load_config, new_log_dir


def apply_override(cfg: dict, item: str) -> None:
    """rules.decks=6, model.max_think=256, seat.3.kind=basic (seat.N addresses the seat numbered N)."""
    key, _, raw = item.partition("=")
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw
    parts = key.split(".")
    node = cfg
    if parts[0] == "seat" and len(parts) == 3:
        seats = cfg.setdefault("seat", [])
        node = next((s for s in seats if s["seat"] == int(parts[1])), None)
        if node is None:
            node = {"seat": int(parts[1])}
            seats.append(node)
        parts = parts[2:]
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rounds", type=int, default=None, help="overrides the config; 0 = until everyone is broke")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set rules.decks=6 --set seat.3.condition=coached")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for item in a.set:
        apply_override(cfg, item)
    if a.seed is not None:
        cfg["seed"] = a.seed
    rounds = a.rounds if a.rounds is not None else cfg.get("rounds", 100)
    s = Session(cfg, log_dir=None if a.no_log else new_log_dir(cfg.get("name", "session")))
    n = asyncio.run(s.run(rounds))
    print(f"{n} rounds played" + (f", log: {s.log_dir}" if s.log_dir else ""))
    print(s.summary())


if __name__ == "__main__":
    main()
