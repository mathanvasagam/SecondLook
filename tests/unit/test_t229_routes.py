"""T229: the face memory's settings routes of the live server (/api/faces/*), with a stand-in detector and embedder."""
import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
import test_live_server as T
import test_t229_face as TF

from secondlook.watch import live_server as L


def served_with_faces(fm):
    tracks = SimpleNamespace(latest=lambda: {"t": None, "persons": []}, recent_frames=list)
    system = T.make_system_with(tracks)
    emb = SimpleNamespace(embed=lambda crops: np.zeros((len(crops), 8)))
    return TestClient(L.create_live_app(system, T.KEY, embedder=emb, faces=fm)), {"X-LV-Key": T.KEY}


def test_settings_routes():
    fm = TF.memory(None, TF.Clock())
    fm.cfg["match"]["reject"] = -1.0      # T242 (C-3): the two stand-in faces are orthogonal; here both must count as P1's samples
    fm.process((1, TF.crop(2), 0.0))
    fm.bind(1, "P1")
    fm.process((1, TF.crop(2), 1.0))
    fm.process((1, TF.crop(6), 2.0))
    client, key = served_with_faces(fm)
    with client as c:
        assert c.get("/api/faces").status_code == 401                       # the access key is needed
        j = c.get("/api/faces", headers=key).json()
        assert j["retention"] == "1d" and j["people"] == 1 and j["counts"] == {"P1": 2}
        assert "emb" not in json.dumps(j)
        assert c.get("/api/state", headers=key).json()["faces"]["counts"] == {"P1": 2}
        js = {**key, "content-type": "application/json"}
        assert c.post("/api/faces/retention", content=b'{"mode":"hours","value":6}', headers=key).status_code == 415      # not JSON: no form post
        assert c.post("/api/faces/retention", json={"mode": "hours", "value": 6}, headers=key).json()["retention"] == "6h"
        assert c.post("/api/faces/retention", json={"mode": "days", "value": 9}, headers=key).status_code == 400
        assert c.post("/api/faces/retention", json={"retention": "week"}, headers=key).json()["retention"] == "week"
        assert c.post("/api/faces/forget", json={"label": "../x"}, headers=key).status_code == 400
        assert c.post("/api/faces/forget", json={"label": "P1"}, headers=key).json() == {"forgotten": "P1", "had_faces": True}
        assert c.get("/api/faces/export", headers=key).json()["n_people"] == 0
        assert c.post("/api/faces/forget_all", content=b"not json", headers=js).status_code == 400
        assert c.post("/api/faces/forget_all", json={}, headers=key).json() == {"forgotten": 0}


def test_settings_routes_answer_503_when_the_memory_is_off():
    client, key = served_with_faces(None)
    with client as c:
        assert c.get("/api/faces", headers=key).status_code == 503
        assert c.post("/api/faces/forget_all", json={}, headers=key).status_code == 503
        assert "faces" not in c.get("/api/state", headers=key).json()
