"""The table in a browser:  python -m blackjack.serve --config configs/default.toml  then open http://127.0.0.1:8000

One process: web server, live session and (if an LLM sits at the table) the model.
The browser is a spectator with a queue: the engine never waits for an animation, it only
stays at most one round ahead of what the browser has shown (see Live._gate).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .rules import Rules
from .run import apply_override
from .session import ROOT, Session, load_config, new_log_dir

class FreshFiles(StaticFiles):
    """Static files that the browser must revalidate, so an edited script is never served stale."""

    async def get_response(self, path, scope):
        res = await super().get_response(path, scope)
        res.headers["Cache-Control"] = "no-cache"
        return res


WEB = ROOT / "web"
RUNS = ROOT / "runs"


class Live:
    """The one live session of this server and the browsers watching it."""

    def __init__(self, config: dict, log=True):
        self.base_config = config
        self.log = log
        self.clients: dict[WebSocket, asyncio.Queue] = {}
        self.session: Session | None = None
        self.task: asyncio.Task | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.paused = False
        self.acked = 0            # last round some browser has finished showing
        self.asking = None        # the unanswered "asking" event, for browsers that join late
        self.error = None
        self.gen = 0              # counts sessions, so events of a stopped one are dropped

    # ----- session lifecycle
    def start(self, config: dict):
        self.stop()
        self.gen += 1
        gen = self.gen
        self.loop = asyncio.get_running_loop()
        self.paused, self.acked, self.asking, self.error = False, 0, None, None
        log_dir = new_log_dir(config.get("name", "session") + "-live") if self.log else None
        self.session = Session(config, log_dir=log_dir)
        self._send_all(self.hello())          # carries session_start; everything after it is streamed
        self.session.listeners.append(lambda ev: self._from_engine(gen, ev))
        self.task = asyncio.create_task(self._run(self.session, int(config.get("rounds", 0) or 0)))

    def stop(self):
        if self.task and not self.task.done():
            self.task.cancel()
        if self.session:
            self.session.listeners.clear()
            for p in self.session.players.values():
                w = getattr(p, "waiting", None)
                if w and not w[1].done():
                    w[1].cancel()
            try:
                self.session.close()
            except Exception:
                pass
        self.task = None

    async def _run(self, session: Session, rounds: int):
        try:
            n = 0
            while rounds == 0 or n < rounds:
                await self._gate(session)
                if not await session.play_round():
                    break
                n += 1
            session.close()
        except asyncio.CancelledError:
            raise
        except Exception as e:                      # show it in the browser instead of dying silently
            import traceback
            traceback.print_exc()
            self.error = f"{type(e).__name__}: {e}"
            self._send_all({"t": "error", "text": self.error})

    async def _gate(self, session: Session):
        """Hold the next round while paused, unwatched, or more than one round ahead of the viewers."""
        while self.paused or not self.clients or session.table.round - self.acked > 1:
            await asyncio.sleep(0.05)

    # ----- events out
    def _from_engine(self, gen: int, ev: dict):
        # may be called from the model's worker thread (streamed thinking)
        self.loop.call_soon_threadsafe(self._deliver, gen, ev)

    def _deliver(self, gen: int, ev: dict):
        if gen != self.gen:
            return
        if ev["t"] == "asking":
            self.asking = ev
        elif ev["t"] in ("bet", "insurance", "decision"):
            if self.asking:
                left = [s for s in self.asking["seats"] if s["seat"] != ev["seat"]]
                self.asking = {**self.asking, "seats": left} if left else None
        self._send_all(ev)

    def _send_all(self, ev: dict):
        msg = json.dumps(ev)
        for q in self.clients.values():
            q.put_nowait(msg)

    def hello(self) -> dict:
        s = self.session
        return {"t": "hello", "config": s.config if s else self.base_config, "running": bool(s),
                "events": list(s.events) if s else [], "asking": self.asking, "paused": self.paused,
                "log": s.log_dir.name if s and s.log_dir else None, "error": self.error}

    # ----- messages in
    def receive(self, msg: dict):
        kind = msg.get("type")
        if kind == "ack":
            self.acked = max(self.acked, int(msg.get("round", 0)))
        elif kind == "decision" and self.session:
            p = self.session.players.get(int(msg.get("seat", -1)))
            if p is not None and p.kind == "human":
                p.answer(str(msg.get("choice")))
        elif kind == "control":
            a = msg.get("action")
            if a in ("pause", "resume"):
                self.paused = a == "pause"
                self._send_all({"t": "paused", "paused": self.paused})
            elif a == "stop":
                self.stop()


def presets() -> dict:
    out = {}
    for f in sorted((ROOT / "configs").glob("*.toml")):
        cfg = load_config(f)
        if cfg.get("seat"):
            out[f.stem] = cfg
    return out


def list_runs() -> list[dict]:
    out = []
    if RUNS.is_dir():
        for d in sorted(RUNS.iterdir(), reverse=True):
            f = d / "events.jsonl"
            if f.is_file() and f.stat().st_size:
                cfg = {}
                try:
                    cfg = json.loads((d / "config.json").read_text())
                except Exception:
                    pass
                out.append({"id": d.name, "bytes": f.stat().st_size,
                            "seats": [{"seat": s["seat"], "kind": s["kind"]} for s in cfg.get("seat", [])]})
    return out


def make_app(config: dict, log=True, autostart=False) -> FastAPI:
    """autostart: deal the config's table as soon as the first browser connects."""
    app = FastAPI(title="blackjack")
    live = Live(config, log=log)
    pending = [autostart]
    app.state.live = live

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/config")
    def get_config():
        defaults = Rules()
        return {"config": live.session.config if live.session else live.base_config, "presets": presets(),
                "rules_defaults": {**defaults.__dict__, "bet_ladder": list(defaults.bet_ladder)},
                "kinds": ["basic", "random", "counter", "llm", "human"]}

    @app.post("/api/session")
    async def new_session(config: dict):
        cfg = copy.deepcopy(config)
        try:
            Rules.from_dict(cfg.get("rules", {}))
            live.start(cfg)
        except Exception as e:
            raise HTTPException(400, f"{type(e).__name__}: {e}")
        return {"ok": True, "log": live.session.log_dir.name if live.session.log_dir else None}

    @app.get("/api/runs")
    def runs():
        return list_runs()

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str):
        f = (RUNS / run_id / "events.jsonl").resolve()
        if RUNS.resolve() not in f.parents or not f.is_file():
            raise HTTPException(404, "no such run")
        return PlainTextResponse(f.read_text())

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        if pending[0]:
            pending[0] = False
            live.start(copy.deepcopy(config))
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait(json.dumps(live.hello()))
        live.clients[sock] = q

        async def pump():
            while True:
                await sock.send_text(await q.get())

        sender = asyncio.create_task(pump())
        try:
            while True:
                live.receive(json.loads(await sock.receive_text()))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel()
            live.clients.pop(sock, None)

    app.mount("/", FreshFiles(directory=WEB), name="web")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.toml"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--rounds", type=int, default=0, help="stop after this many rounds (default 0: play until stopped)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-start", action="store_true", help="open on the setup screen instead of starting the config's table")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for item in a.set:
        apply_override(cfg, item)
    cfg["rounds"] = a.rounds
    app = make_app(cfg, log=not a.no_log, autostart=not a.no_start)
    print(f"table: http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
