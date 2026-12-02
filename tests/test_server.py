"""The live server: a browser's view of a session over the websocket, the human seat, replay files."""

import json
import warnings

import pytest

warnings.simplefilter("ignore")
from starlette.testclient import TestClient  # noqa: E402

from blackjack import serve  # noqa: E402

SCRIPTED = {"name": "t", "seed": 2, "rounds": 3,
            "seat": [{"seat": 1, "kind": "basic"}, {"seat": 4, "kind": "counter", "sit_out": True}]}
# human on seat 2 gets 8 8 against an ace: insurance, then a split
HUMAN = {"name": "h", "seed": 5, "rounds": 1,
         "stacked": ["8h", "Ac", "8d", "5s", "3c", "Td", "9h", "2d", "Kc", "6h", "4s", "Qd", "5d", "9c"],
         "seat": [{"seat": 2, "kind": "human"}]}


def read_until(ws, pred, limit=3000):
    seen = []
    for _ in range(limit):
        ev = json.loads(ws.receive_text())
        seen.append(ev)
        if pred(ev):
            return seen
    raise AssertionError("event never came; last: %r" % seen[-3:])


def test_scripted_session_streams_in_order_and_waits_for_acks():
    app = serve.make_app(SCRIPTED, log=False)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["t"] == "hello" and not hello["running"]
        assert client.post("/api/session", json=SCRIPTED).status_code == 200
        hello = read_until(ws, lambda e: e["t"] == "hello")[-1]
        assert hello["running"] and hello["events"][0]["t"] == "session_start"
        events = list(hello["events"])
        # without acks the engine may only run one round ahead: it stops after round 2
        events += read_until(ws, lambda e: e["t"] == "round_end" and e["round"] == 2)
        ws.send_text(json.dumps({"type": "ack", "round": 2}))
        events += read_until(ws, lambda e: e["t"] == "session_end")
        idx = [e["i"] for e in events if "i" in e]
        assert idx == list(range(len(idx)))
        assert [e["round"] for e in events if e["t"] == "round_end"] == [1, 2, 3]
        rule = next(e for e in events if e["t"] == "bet" and e["seat"] == 1)["meta"]["rule"]
        assert "minimum bet" in rule
        assert "true count" in next(e for e in events if e["t"] == "bet" and e["seat"] == 4)["meta"]["rule"]


def test_human_seat_plays_insurance_and_a_split():
    app = serve.make_app(HUMAN, log=False)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        client.post("/api/session", json=HUMAN)

        seen = []

        def asked(kind):
            seen.extend(read_until(ws, lambda e: e["t"] == "asking"))
            ev = seen[-1]
            assert ev["seats"][0]["player"] == "human" and ev["seats"][0]["kind"] == kind, ev
            return ev["seats"][0]

        def answer(choice):
            ws.send_text(json.dumps({"type": "decision", "seat": 2, "choice": choice}))

        assert "200" in asked("bet")["legal"]
        answer("banana")                      # not legal: ignored, the table keeps waiting
        answer("200")
        assert asked("insurance")["legal"] == ["yes", "no"]
        answer("yes")
        assert "split" in asked("play")["legal"]
        answer("split")
        first = asked("play")
        assert first["hand"] == 0 and first["cards"] == ["8h", "3c"]
        answer("stand")
        second = asked("play")
        assert second["hand"] == 1 and second["cards"] == ["8d", "Td"]
        answer("stand")
        events = seen + read_until(ws, lambda e: e["t"] == "session_end")
        payouts = [(e["hand"], e["outcome"]) for e in events if e["t"] == "payout"]
        assert (None, "insurance_lost") in payouts and len([p for p in payouts if p[0] is not None]) == 2


def test_late_browser_gets_the_story_so_far_and_bad_config_is_refused():
    app = serve.make_app(SCRIPTED, log=False)
    with TestClient(app) as client:
        assert client.post("/api/session", json={"seat": [{"seat": 1, "kind": "basic"}], "rules": {"dekcs": 2}}).status_code == 400
        with client.websocket_connect("/ws") as ws:
            json.loads(ws.receive_text())
            client.post("/api/session", json=SCRIPTED)
            read_until(ws, lambda e: e["t"] == "round_end" and e["round"] == 1)
        with client.websocket_connect("/ws") as ws2:
            hello = json.loads(ws2.receive_text())
            assert hello["running"] and any(e["t"] == "round_end" for e in hello["events"])
        cfg = client.get("/api/config").json()
        assert "human" in cfg["kinds"] and "default" in cfg["presets"] and cfg["rules_defaults"]["decks"] == 2


def test_replay_files(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "RUNS", tmp_path)
    d = tmp_path / "20260101-000000-x"
    d.mkdir()
    (d / "events.jsonl").write_text('{"t": "session_start"}\n')
    (d / "config.json").write_text(json.dumps(SCRIPTED))
    with TestClient(serve.make_app(SCRIPTED, log=False)) as client:
        runs = client.get("/api/runs").json()
        assert runs[0]["id"] == d.name and runs[0]["seats"][1]["kind"] == "counter"
        assert client.get(f"/api/runs/{d.name}/events").text.startswith('{"t": "session_start"}')
        assert client.get("/api/runs/nope/events").status_code == 404
        assert client.get("/api/runs/..%2F..%2Fpyproject.toml/events").status_code == 404
        assert "<canvas" in client.get("/").text
