"""Item 2: false-alarm memory with contrastive prototypes (watch/suppress.py), its loop hook, the history rows and the dashboard note."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest
from test_dash_demo import DASH_HTML, DASH_JS, block
from test_t345_alert_emission import _of, _wloop

from secondlook.watch import history as HI
from secondlook.watch import suppress as SUP

NODE = shutil.which("node")
D = 8


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("LV_", "SECONDLOOK_")):
            monkeypatch.delenv(k, raising=False)


def v(*xs) -> np.ndarray:
    a = np.zeros(D, dtype=np.float32)
    a[: len(xs)] = xs
    return a / np.linalg.norm(a)


def near(base: np.ndarray, cos: float, axis: int = 7) -> np.ndarray:
    """A unit vector at cosine `cos` from the unit vector `base` (rotated toward `axis`)."""
    o = np.zeros(D, dtype=np.float32)
    o[axis] = 1.0
    o -= base * float(base @ o)
    o /= np.linalg.norm(o)
    return (cos * base + np.sqrt(1 - cos * cos) * o).astype(np.float32)


A = v(1)              # the look-alike's vector
T = v(0, 1)           # a true event of the rule, unrelated to A


def bank_with(n_true: int, n_false: int = 1) -> SUP.AlarmBank:
    b = SUP.AlarmBank()
    for i in range(n_false):
        b.add("r1", f"f{i}", A, "false")
    for i in range(n_true):
        b.add("r1", f"t{i}", near(T, 0.99, axis=2 + i % 4), "true")
    return b


def sup(bank, mode="on", tau=0.9, embed=None, **kw) -> SUP.Suppressor:
    bg = SUP.Background()
    bg._tau = (tau, 100)
    return SUP.Suppressor(embed or (lambda js: np.stack([A for _ in js])), bank, bg, mode=mode, **kw)


# ---------------------------------------------------------------- the decision
def test_threshold_and_margin():
    f, t = np.stack([A]), np.stack([T])
    assert SUP.decide(near(A, 0.95), f, t, 0.9, False, "on", min_true=1)["action"] == "suppress"
    assert SUP.decide(near(A, 0.89), f, t, 0.9, False, "on", min_true=1)["action"] == "none"      # below tau
    # close to the false alarm, but a true alert is just as close: the margin keeps it
    q = near(A, 0.95)
    t_close = np.stack([near(q, 0.97, axis=3)])
    out = SUP.decide(q, f, t_close, 0.9, False, "on", min_true=1)
    assert out["sim_false"] >= 0.9 and out["sim_false"] <= out["sim_true"] + SUP.MARGIN and out["action"] == "none"
    out = SUP.decide(q, f, np.zeros((0, D)), 0.9, False, "on", min_true=0)
    assert out["sim_true"] == -1.0 and out["n_true"] == 0


def test_life_safety_is_never_suppressed():
    s = sup(bank_with(5))
    assert s.check("r1", A, life_safety=False)["action"] == "suppress"
    assert s.check("r1", A, life_safety=True)["action"] == "tag"


def test_fewer_than_three_true_alerts_only_tag():
    for n in (0, 1, 2):
        assert sup(bank_with(n)).check("r1", A, False)["action"] == "tag"
    assert sup(bank_with(3)).check("r1", A, False)["action"] == "suppress"


def test_modes(monkeypatch):
    assert SUP.mode_from_env({}) == "tag"
    assert SUP.mode_from_env({"LV_SUPPRESS": "ON"}) == "on"
    assert SUP.mode_from_env({"LV_SUPPRESS": "nonsense"}) == "tag"
    assert sup(bank_with(5), mode="tag").check("r1", A, False)["action"] == "tag"
    off = sup(bank_with(5), mode="off")
    assert off.check("r1", A, False)["action"] == "none" and not off.wants("r1")


def test_tau_from_the_reservoir():
    bg = SUP.Background(cap=64, gap_s=300.0, min_pairs=50)
    assert bg.tau() == SUP.TAU_COLD
    rng = np.random.default_rng(0)
    for i in range(40):      # vectors spread over the sphere: their far pairs are far below the floor
        bg.add(i * 60.0, rng.normal(size=D))
    tau, pairs = bg.tau_pairs()
    assert pairs >= 50 and tau == SUP.TAU_FLOOR
    bg2 = SUP.Background(cap=64, gap_s=300.0, min_pairs=50)
    base = v(1, 1)
    for i in range(40):      # one still room: the far pairs are all very close, tau rises above the floor
        bg2.add(i * 60.0, near(base, 0.995 - 0.0005 * (i % 5), axis=2 + i % 5))
    assert bg2.tau() > 0.95
    near_only = SUP.Background(min_pairs=1)
    near_only.add(0.0, A)
    near_only.add(60.0, A)      # less than gap_s apart: no pair counts
    assert near_only.tau_pairs() == (SUP.TAU_COLD, 0)


def test_verdict_change_replaces_and_cap():
    b = SUP.AlarmBank(max_per_rule=4)
    b.add("r1", "a1", A, "false")
    b.add("r1", "a1", A, "true")
    aids, _fv, tv = b.split("r1")
    assert aids == [] and len(tv) == 1 and b.n_false("r1") == 0
    for i in range(6):
        b.add("r1", f"x{i}", A, "false")
    assert b.counts()["r1"] == {"true": 0, "false": 4} and b.verdict("x0") is None and b.verdict("x5") == "false"


def test_persistence_round_trip(tmp_path):
    key = os.urandom(32)
    path = tmp_path / SUP.BANK_FILE
    b = SUP.AlarmBank(path, key)
    b.add("r1", "a1", A, "false")
    b.add("r1", "a2", T, "true")
    b.background = [(1.0, A), (400.0, T)]
    assert b.save()
    raw = path.read_bytes()
    assert A.tobytes() not in raw and b"a1" not in raw      # encrypted at rest
    b2 = SUP.AlarmBank(path, key)
    assert b2.load() and b2.verdict("a1") == "false" and b2.verdict("a2") == "true"
    assert np.allclose(b2.split("r1")[1][0], A) and len(b2.background) == 2
    assert not SUP.AlarmBank(path, os.urandom(32)).load()      # the wrong key: empty, no error
    ram = SUP.AlarmBank(tmp_path / "other.bin", None)      # no key: RAM only
    ram.add("r1", "a1", A, "false")
    assert not ram.save() and not (tmp_path / "other.bin").exists()


# ---------------------------------------------------------------- the vector of an alert
def _jpeg(w=64, h=48, color=(200, 10, 10)) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (w, h), color).save(out, format="JPEG")
    return out.getvalue()


def test_alert_vector_crops_the_padded_box_and_averages_three_frames():
    from PIL import Image
    seen = []

    def embed(js):
        seen.append([Image.open(io.BytesIO(j)).size for j in js])
        return np.stack([v(1, k) for k in range(len(js))])
    frames = [_jpeg() for _ in range(8)]
    vec = SUP.alert_vector(embed, frames, box=[10, 10, 30, 30])
    assert seen[-1] == [(26, 26)] * 3      # 20 px box, 15 % on each side
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    SUP.alert_vector(embed, frames, box=None)
    assert seen[-1] == [(64, 48)] * 3
    assert SUP.alert_vector(embed, [], None) is None


# ---------------------------------------------------------------- the deadline
def test_deadline_gives_unchecked_without_blocking():
    gate = threading.Event()

    def slow(js):
        gate.wait(5)
        return np.stack([A for _ in js])
    s = sup(bank_with(5), embed=slow, deadline_s=0.05)
    t0 = time.monotonic()
    out = s.check_alert("r1", [b"x"], None, False)
    assert out == {"action": "unchecked", "reason": "deadline"} and time.monotonic() - t0 < 1.0
    gate.set()
    s.close()


def test_no_rated_false_alarm_costs_no_embedding():
    calls = []
    s = sup(bank_with(5, n_false=0), embed=lambda js: calls.append(js) or np.stack([A for _ in js]))
    assert s.check_alert("r1", [b"x"], None, False) is None and calls == []
    s.close()


def test_feedback_feeds_the_bank_and_undo_removes_the_match():
    class Hist:
        def __init__(self):
            self.details = {}

        def clip_bytes(self, aid, name):
            return b"jpeg"

        def alert(self, aid):
            return {"detail": self.details.get(aid, {})}
    h = Hist()
    s = sup(SUP.AlarmBank(), embed=lambda js: np.stack([A for _ in js]))
    s.on_feedback({"type": "alert_feedback", "id": "a1", "verdict": "false", "rule_id": "r1"}, h).result(5)
    assert s.bank.verdict("a1") == "false"
    h.details["a9"] = {"suppressed": True, "suppress": {"action": "suppress", "match": "a1"}}
    s.on_feedback({"type": "alert_feedback", "id": "a9", "verdict": "true", "rule_id": "r1"}, h).result(5)
    assert s.bank.verdict("a1") is None and s.bank.verdict("a9") == "true"
    s.close()


# ---------------------------------------------------------------- the loop
class FakeSuppressor:
    def __init__(self, action):
        self.action, self.calls = action, []

    def wants(self, rid):
        return True

    def check_alert(self, rid, jpegs, box, life):
        self.calls.append((rid, len(jpegs), box, life))
        return {"action": self.action, "sim_false": 0.95, "sim_true": 0.2, "tau": 0.9, "n_true": 3, "n_false": 1}


def _fire(action):
    loop, sc, ev, win = _wloop()
    loop.suppressor = FakeSuppressor(action)
    win(4, 0.9)
    sc.answer(sc.jobs[-1]["token"], 0.95)
    loop.poll_confirms()
    return loop, ev


def test_loop_tag_attaches_the_note():
    loop, ev = _fire("tag")
    al = _of(ev, "alert")
    assert len(al) == 1 and al[0]["suppress"]["action"] == "tag" and not _of(ev, "alert_suppressed")
    assert loop.suppressor.calls and loop.suppressor.calls[0][0] == loop.rule_id(loop.items[0])


def test_loop_suppress_holds_the_alert_back_and_disarms_the_rule():
    loop, ev = _fire("suppress")
    assert not _of(ev, "alert")
    sp = _of(ev, "alert_suppressed")
    assert len(sp) == 1 and sp[0]["suppress"]["action"] == "suppress" and sp[0]["label"] == "drinking"
    assert "drinking" in loop._disarmed and loop.drop_stats["suppressed"] == 1


def test_loop_unchecked_is_delivered():
    _loop, ev = _fire("unchecked")
    assert _of(ev, "alert")[0]["suppress"] == {"action": "unchecked", "sim_false": 0.95, "sim_true": 0.2, "tau": 0.9, "n_true": 3,
                                                "n_false": 1}


# ---------------------------------------------------------------- the history
def test_history_stores_a_suppressed_alert_flagged(tmp_path):
    hs = HI.HistoryStore(tmp_path / "h", key=os.urandom(32))
    try:
        sup_note = {"action": "suppress", "sim_false": 0.95, "match": "x"}
        ev = {"type": "alert_suppressed", "t": 3.0, "label": "drinking", "p_yes": 0.9, "suppress": sup_note, "who_box": [1, 2, 3, 4]}
        hs.on_event(ev)
        hs.on_event({"type": "alert", "t": 9.0, "label": "drinking", "p_yes": 0.9})
        hs.flush()
        got = hs.alert(ev["id"])
        assert got["suppressed"] is True and got["suppress"]["action"] == "suppress"
        assert got["detail"]["suppressed"] is True and got["detail"]["who_box"] == [1, 2, 3, 4]
        assert hs.sessions()["sessions"][0]["n_alerts"] == 1      # the suppressed one is not counted
        rated = hs.rate(ev["id"], "true")      # the undo
        assert rated is not None and rated["verdict"] == "true"
    finally:
        hs.close()


# ---------------------------------------------------------------- the dashboard
def test_dashboard_has_the_group_and_no_inner_html():
    assert 'id="alerts-suppressed"' in DASH_HTML and 'id="suppressed-n"' in DASH_HTML
    assert "innerHTML" not in block(DASH_JS, "suppress helpers")
    assert 'e.type === "alert_suppressed"' in DASH_JS


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_dashboard_note_text():
    js = block(DASH_JS, "suppress helpers") + """
      return [suppressNote({action: "tag", sim_false: 0.9512}), suppressNote({action: "none"}), suppressNote(null),
        splitSuppressed([{id: 1, suppressed: true}, {id: 2}]).held.length];"""
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            "const r=new Function(j.js)();console.log(JSON.stringify(r===undefined?null:r));")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["Looks like a past false alarm (cos 0.95)", "", "", 1]
