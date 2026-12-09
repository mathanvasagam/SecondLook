"""T337: blocking routes off the event loop (F07-2) and Conn ack/pong priority lane + fast encode (F08 RC4b, RC4a)."""
import asyncio
import contextlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import test_live_server as T
import test_t229_face as TF
from fastapi.testclient import TestClient

from secondlook.watch import face as FC
from secondlook.watch import live_server as LS


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


class _ProbeStore:
    enabled = True

    def __init__(self, seen: list) -> None:
        self.seen = seen

    def save(self, people) -> bool:
        self.seen.append(("store.save", _on_loop()))
        return True

    def delete(self) -> None:
        self.seen.append(("store.delete", _on_loop()))

    def load(self) -> dict:
        return {}


def _faces_client(seen: list):
    fm = TF.memory(None, TF.Clock())
    fm.store = _ProbeStore(seen)
    fm.on_saved = lambda: seen.append(("volume.commit", _on_loop()))
    tracks = SimpleNamespace(latest=lambda: {"t": None, "persons": []}, recent_frames=list)
    emb = SimpleNamespace(embed=lambda crops: np.zeros((len(crops), 8)))
    app = LS.create_live_app(T.make_system_with(tracks), T.KEY, embedder=emb, faces=fm)
    stable = app.state.live.labels.stable
    if stable is not None:
        real_clear = stable.memory.clear

        def wrapped_clear(*args, **kwargs):
            seen.append(("stable.memory.clear", _on_loop()))
            return real_clear(*args, **kwargs)

        stable.memory.clear = wrapped_clear
    return TestClient(app), {"X-LV-Key": T.KEY}


# ---------------------------------------------------------------- F07-2: blocking routes off the loop
@pytest.mark.parametrize("path,body", [("/api/faces/forget", {"label": "P1"}), ("/api/faces/forget_all", {})])
def test_defect_faces_routes_commit_off_the_event_loop(path: str, body: dict):
    seen: list = []
    client, key = _faces_client(seen)
    with client as c:
        r = c.post(path, json=body, headers=key)
        assert r.status_code == 200
    assert seen, "no save/commit happened"
    assert not any(flag for _, flag in seen), f"{path}: ran on the event loop: {seen}"


def test_defect_faces_retention_write_off_the_event_loop(monkeypatch):
    seen: list = []
    client, key = _faces_client(seen)
    real = FC.FaceMemory.set_retention
    monkeypatch.setattr(FC.FaceMemory, "set_retention", lambda self, v: (seen.append(("set_retention", _on_loop())), real(self, v))[1])
    with client as c:
        r = c.post("/api/faces/retention", json={"mode": "hours", "value": 6}, headers=key)
        assert r.status_code == 200
        assert r.json()["retention"] == "6h"
        bad = c.post("/api/faces/retention", json={"mode": "bogus"}, headers=key)
        assert bad.status_code == 400
    assert seen and not any(flag for _, flag in seen), f"ran on the event loop: {seen}"


def test_defect_revoke_all_commit_off_the_event_loop(tmp_path):
    seen: list = []
    history = SimpleNamespace(root=str(tmp_path), commit=lambda: seen.append(("history.commit", _on_loop())))
    app = LS.create_live_app(T.make_system(), T.KEY, history=history)
    with TestClient(app, base_url="https://testserver") as c:
        seen.clear()
        r = c.post(LS.REVOKE_PATH, headers={"X-LV-Key": T.KEY})
        assert r.status_code == 200
        assert r.json()["revoked"] is True
        assert seen, "history.commit not called by revoke_all"
        assert not any(flag for _, flag in seen), f"ran on the event loop: {seen}"


# ---------------------------------------------------------------- F08 RC4b: priority lane for pong and ack
class _FakeWS:
    def __init__(self, on_send=None) -> None:
        self.sent: list[dict] = []
        self._on_send = on_send

    async def send_text(self, text: str) -> None:
        msg = json.loads(text)
        self.sent.append(msg)
        if self._on_send is not None:
            await self._on_send(msg)


def test_defect_pong_and_ack_priority_lane_ahead_of_status_and_alert():
    async def run() -> tuple[list[str], list[str]]:
        ws = _FakeWS()
        c = LS.Conn(ws, "phone")
        c.send({"type": "status", "x": 1})
        c.send({"type": "alert", "id": "a"})
        c.send({"type": "pong", "t_ms": 1.0})
        c.send({"type": "ack", "seq": 7})
        out_types = [m["type"] for m in c.out]
        task = asyncio.create_task(c.writer())
        try:
            for _ in range(50):
                if len(ws.sent) >= 4:
                    break
                await asyncio.sleep(0.005)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        return out_types, [m["type"] for m in ws.sent]

    out_types, sent_types = asyncio.run(run())
    assert "pong" not in out_types and "ack" not in out_types
    assert sent_types == ["pong", "ack", "status", "alert"]


def test_prio_drains_between_out_messages_and_before_slots():
    async def run() -> list[tuple[str, int | None]]:
        c_holder: list[LS.Conn] = []
        injected = False

        async def on_send(msg: dict) -> None:
            nonlocal injected
            if msg["type"] == "status" and not injected:
                injected = True
                c_holder[0].send({"type": "ack", "seq": 10})
                c_holder[0].send({"type": "pong", "t_ms": 2.0})

        ws = _FakeWS(on_send=on_send)
        c = LS.Conn(ws, "phone")
        c_holder.append(c)
        c.send({"type": "state", "v": 1})
        c.send({"type": "overlay", "v": 2})
        c.send({"type": "status", "seq": 1})
        c.send({"type": "alert", "id": "a"})
        task = asyncio.create_task(c.writer())
        try:
            for _ in range(50):
                if len(ws.sent) >= 6:
                    break
                await asyncio.sleep(0.005)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        return [(m["type"], m.get("seq")) for m in ws.sent]

    sent = asyncio.run(run())
    assert sent == [
        ("status", 1),
        ("ack", 10),
        ("pong", None),
        ("alert", None),
        ("state", None),
        ("overlay", None),
    ]


def test_prio_not_counted_against_max_out_and_keep_types_preserved():
    async def run() -> tuple[int, list[str]]:
        c = LS.Conn(_FakeWS(), "phone")
        c.send({"type": "alert", "id": "keep-me"})
        for i in range(LS.MAX_OUT - 1):
            c.send({"type": "status", "i": i})
        assert len(c.out) == LS.MAX_OUT
        c.send({"type": "pong", "t_ms": 1.0})
        c.send({"type": "ack", "seq": 1})
        assert len(c.out) == LS.MAX_OUT
        c.send({"type": "status", "i": "overflow"})
        assert len(c.out) == LS.MAX_OUT
        return len(c.prio), [m["type"] for m in c.out]

    prio_len, out_types = asyncio.run(run())
    assert prio_len == 2
    assert out_types[0] == "alert"
    assert "pong" not in out_types and "ack" not in out_types


# ---------------------------------------------------------------- F08 RC4a: direct json.dumps for ack/pong
def test_defect_jsonable_encoder_skipped_for_ack_and_pong(monkeypatch):
    calls: list[str | None] = []
    real = LS.jsonable_encoder
    monkeypatch.setattr(LS, "jsonable_encoder", lambda m: calls.append(m.get("type")) or real(m))

    ack = {"type": "ack", "seq": 9}
    pong = {"type": "pong", "t_ms": 1.0, "server_ms": 2.0}
    assert LS.Conn._text(ack) == json.dumps(real(ack))
    assert LS.Conn._text(pong) == json.dumps(real(pong))
    assert calls == []

    assert LS.Conn._text({"type": "status", "x": 1}) == json.dumps({"type": "status", "x": 1})
    assert calls == ["status"]
