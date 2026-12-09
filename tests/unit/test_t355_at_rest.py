"""T355: at-rest encryption for alert clips, thumbnails, keyframe tracks, history.sqlite, and memory.sqlite."""
import base64
import json
import os
import sqlite3
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi.testclient import TestClient

from secondlook.watch import history as H
from secondlook.watch import keyframes as KF
from secondlook.watch import memory as M
from secondlook.watch import web

KEY_BYTES = b"t355-secret-key!" * 2
KEY_B64 = base64.urlsafe_b64encode(KEY_BYTES).decode()
OTHER_KEY_B64 = base64.urlsafe_b64encode(b"wrong-secret-key" * 2).decode()


def _jpeg_bytes(val: int = 128, w: int = 64, h: int = 48) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), val, np.uint8))
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------------ Ported F10 C6 reproducers (fail on main, pass on t355)
def test_c6_alert_clip_frames_are_encrypted(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_MEMORY_KEY", KEY_B64)
    buf = _jpeg_bytes()
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9)
    try:
        h._write_clip("s1", "a1", [buf])
    finally:
        h.close()
    raw = (tmp_path / "clips" / "s1" / "a1" / "0.jpg").read_bytes()
    assert not raw.startswith(b"\xff\xd8"), "the alert frame is a plain JPEG on the volume"


def test_c6_history_sqlite_is_encrypted(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_MEMORY_KEY", KEY_B64)
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9)
    h.close()
    head = (tmp_path / "history.sqlite").read_bytes()[:16]
    assert head != b"SQLite format 3\x00", "history.sqlite is a plain SQLite file"


def test_c6_memory_sqlite_is_encrypted(tmp_path, monkeypatch):
    pytest.importorskip("langgraph.store.sqlite")
    monkeypatch.setenv("LV_MEMORY_KEY", KEY_B64)
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9, memory=True)
    h.close()
    head = (tmp_path / "memory.sqlite").read_bytes()[:16]
    assert head != b"SQLite format 3\x00", "memory.sqlite is a plain SQLite file"


def test_c6_keyframe_tracks_column_is_encrypted(tmp_path):
    buf = _jpeg_bytes()
    s = KF.KeyframeStore(tmp_path, key=b"k" * 32, commit_every_s=1e9)
    s.add("s1", 1000, buf, [{"label": "P7", "id": 3, "box": [1, 2, 3, 4]}])
    s.flush()
    s.close()
    db = sqlite3.connect(str(tmp_path / KF.INDEX_NAME))
    (tracks,) = db.execute("SELECT tracks FROM kf").fetchone()
    db.close()
    jpg_on_disk = any(
        f.read_bytes().find(b"\xff\xd8\xff") >= 0
        for f in tmp_path.rglob("*")
        if f.is_file() and f.suffix != ".sqlite" and "sqlite" not in f.name
    )
    assert not jpg_on_disk
    assert "P7" not in tracks, "the keyframe tracks (labels and boxes) are plaintext JSON in keyframes.sqlite"


# ------------------------------------------------------------------ Requirements 1-3: Clips, thumbnails, routes, keyless behavior
def test_clips_and_thumb_aesgcm_aad_and_fresh_nonce(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_MEMORY_KEY", KEY_B64)
    frame = _jpeg_bytes(42, w=640, h=360)
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9)
    try:
        h._write_clip("s1", "a1", [frame, frame])
    finally:
        h.close()
    d = tmp_path / "clips" / "s1" / "a1"
    raw0 = (d / "0.jpg").read_bytes()
    raw1 = (d / "1.jpg").read_bytes()
    raw_thumb = (d / "thumb.jpg").read_bytes()
    assert raw0[:2] != b"\xff\xd8" and raw1[:2] != b"\xff\xd8" and raw_thumb[:2] != b"\xff\xd8"
    assert raw0[:KF.NONCE_BYTES] != raw1[:KF.NONCE_BYTES]
    aead = AESGCM(KEY_BYTES)
    assert aead.decrypt(raw0[:KF.NONCE_BYTES], raw0[KF.NONCE_BYTES:], b"s1:a1:0") == frame
    assert aead.decrypt(raw1[:KF.NONCE_BYTES], raw1[KF.NONCE_BYTES:], b"s1:a1:1") == frame
    thumb_pt = aead.decrypt(raw_thumb[:KF.NONCE_BYTES], raw_thumb[KF.NONCE_BYTES:], b"s1:a1:thumb")
    assert thumb_pt.startswith(b"\xff\xd8")


def test_clip_and_thumb_routes_decrypt_fallback_and_reject_tamper(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_MEMORY_KEY", KEY_B64)
    frames = [_jpeg_bytes(10 + k * 20, w=640, h=360) for k in range(H.N_FRAMES)]
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9)
    try:
        with sqlite3.connect(h._envelope.work_path) as db:
            db.execute("INSERT INTO alerts(id, session, t, wall, rule, scope, person, p, confirm_p, sentence, latency_s) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       ("a1", h.session_id, 1.0, "2026-01-01T00:00:00Z", "r", "everyone", None, 0.9, None, None, 1.0))
        h._write_clip(h.session_id, "a1", frames)
        h._envelope.seal()

        app = web.create_app(SimpleNamespace(state=lambda: {"watch": []}), None, None, history=h)
        client = TestClient(app)

        # Normal frame and thumb decryption
        r0 = client.get("/api/history/alerts/a1/frame/0.jpg")
        assert r0.status_code == 200 and r0.content == frames[0]
        rt = client.get("/api/history/alerts/a1/thumb.jpg")
        assert rt.status_code == 200 and rt.content.startswith(b"\xff\xd8")

        # Fallback to last frame when thumb.jpg is absent
        d = tmp_path / "clips" / h.session_id / "a1"
        (d / "thumb.jpg").unlink()
        rt_fb = client.get("/api/history/alerts/a1/thumb.jpg")
        assert rt_fb.status_code == 200 and rt_fb.content == frames[-1]

        # Swapped file (0.jpg bytes placed at 1.jpg) fails AAD check -> 404 with no plaintext
        (d / "1.jpg").write_bytes((d / "0.jpg").read_bytes())
        r_swap = client.get("/api/history/alerts/a1/frame/1.jpg")
        assert r_swap.status_code == 404 and b"\xff\xd8" not in r_swap.content
    finally:
        h.close()

    # Wrong key cannot decrypt clip or history.sqlite
    monkeypatch.setenv("LV_MEMORY_KEY", OTHER_KEY_B64)
    with pytest.raises(InvalidTag):
        H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9)


def test_wrong_key_on_clip_route_returns_404_with_no_plaintext(tmp_path):
    frames = [_jpeg_bytes(50)]
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9, key=KEY_BYTES)
    try:
        with sqlite3.connect(h._envelope.work_path) as db:
            db.execute("INSERT INTO alerts(id, session, t, wall, rule, scope, person, p, confirm_p, sentence, latency_s) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       ("a1", h.session_id, 1.0, "2026-01-01T00:00:00Z", "r", "everyone", None, 0.9, None, None, 1.0))
        h._write_clip(h.session_id, "a1", frames)
        h._aead = AESGCM(base64.urlsafe_b64decode(OTHER_KEY_B64))
        app = web.create_app(SimpleNamespace(state=lambda: {"watch": []}), None, None, history=h)
        r = TestClient(app).get("/api/history/alerts/a1/frame/0.jpg")
        assert r.status_code == 404 and b"\xff\xd8" not in r.content
    finally:
        h.close()


def test_without_key_history_writes_no_clips(tmp_path, monkeypatch):
    monkeypatch.delenv("LV_MEMORY_KEY", raising=False)
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9)
    try:
        h._write_clip("s1", "a1", [_jpeg_bytes()])
        assert not (tmp_path / "clips" / "s1" / "a1").exists()
    finally:
        h.close()


# ------------------------------------------------------------------ Requirement 4: Keyframe tracks round-trip & legacy read
def test_keyframe_tracks_round_trip_and_legacy_plaintext(tmp_path):
    buf = _jpeg_bytes()
    tracks = [{"label": "P7", "id": 3, "box": [1, 2, 3, 4]}]
    s = KF.KeyframeStore(tmp_path, key=KEY_BYTES, commit_every_s=1e9)
    try:
        s.add("s1", 1000, buf, tracks)
        s.flush()
        # Insert a legacy plaintext JSON tracks row directly
        s._db.execute("INSERT INTO kf VALUES(?, ?, ?, ?, ?, ?, NULL)",
                      ("s1", 2000, "keyframes/s1/197001010000.seg", 0, 0, json.dumps(tracks)))
        got = s.window(0, 1500, session="s1")
        assert len(got) == 1 and got[0].tracks == tuple(tracks)
        assert s._decode_tracks("s1", 2000, json.dumps(tracks)) == tuple(tracks)
    finally:
        s.close()


# ------------------------------------------------------------------ Requirement 5 & 6: FTS5 search + legacy migration
def test_memory_fts5_works_when_encrypted(tmp_path):
    pytest.importorskip("langgraph.store.sqlite")
    m = M.MemoryStore(tmp_path / "memory.sqlite", tick_s=0.05, key=KEY_BYTES)
    try:
        m.put(("site", "P1"), "s1:cap:1", {
            "session": "s1", "source": "caption", "person": "P1", "person_id": "P1",
            "text": "P1 is watering the fern", "start_ms": 1000, "end_ms": 2000, "recorded_ms": 2000,
        })
        assert m.flush()
        hits = m.search("watering fern")
        assert len(hits) == 1 and "watering" in hits[0]["text"]
    finally:
        m.close()
    assert (tmp_path / "memory.sqlite").read_bytes()[:16] != b"SQLite format 3\x00"


def test_legacy_plain_sqlite_and_clips_migrate_without_data_loss(tmp_path):
    pytest.importorskip("langgraph.store.sqlite")
    # 1. Create legacy plain history.sqlite + memory.sqlite + plain clip JPEG
    h_plain = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9, memory=True)
    sid = h_plain.session_id
    with sqlite3.connect(h_plain.db_path) as db:
        db.execute("INSERT INTO alerts(id, session, t, wall, rule, scope, person, p, confirm_p, sentence, latency_s) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   ("a0", sid, 1.0, H.iso(h_plain.clock()), "door", "everyone", "P1", 0.9, None, "P1 opened door", 1.0))
    # a recent alert: the retention pass at the next open clears clips of alerts older than keep_days by their wall time
    h_plain.memory.put(("site", "P1"), f"{sid}:cap:1", {
        "session": sid, "source": "caption", "person": "P1", "person_id": "P1",
        "text": "P1 carried a blue mug", "start_ms": 1000, "end_ms": 2000, "recorded_ms": 2000,
    })
    h_plain.memory.flush()
    h_plain.close()
    legacy_jpg = _jpeg_bytes(99)
    clip_dir = tmp_path / "clips" / sid / "a0"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "0.jpg").write_bytes(legacy_jpg)

    assert (tmp_path / "history.sqlite").read_bytes()[:16] == b"SQLite format 3\x00"
    assert (tmp_path / "memory.sqlite").read_bytes()[:16] == b"SQLite format 3\x00"

    # 2. Reopen with encryption key -> migrates both DBs and keeps legacy clip readable
    h_enc = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9, memory=True, key=KEY_BYTES)
    try:
        assert h_enc.alert("a0")["sentence"] == "P1 opened door"
        assert h_enc.clip_bytes("a0", "0.jpg") == legacy_jpg
        hits = h_enc.memory.search("blue mug")
        assert len(hits) == 1 and "blue mug" in hits[0]["text"]
    finally:
        h_enc.close()

    assert (tmp_path / "history.sqlite").read_bytes()[:16] != b"SQLite format 3\x00"
    assert (tmp_path / "memory.sqlite").read_bytes()[:16] != b"SQLite format 3\x00"
    assert not os.path.exists(str(tmp_path / "history.sqlite-wal"))
    assert not os.path.exists(str(tmp_path / "memory.sqlite-wal"))
