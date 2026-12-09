"""T157: mock of the live-cloud API (docs/LIVE_CLOUD_DESIGN.md) for exercising the dashboard without the cloud.

    python-ml scripts/dash_mock_server.py [--port 8765] [--key SECRET]    then open http://127.0.0.1:8765/dash[?k=SECRET]

Serves the control app at /app/ with a mock of its API (T226) and dash.html / dash.css / dash.js from src/secondlook/watch/static and the contract routes with moving synthetic data:
a generated frame with 3 people, rules, an alert about every 8 s, history for 3 sessions. With --key, every /api, /ws and
/dash request needs the key (header X-LV-Key or query k); the two static assets are public. No model, no network.

The new UI (docs/UI_REDESIGN.md section 12) is served at /ui/ with the control proxy in miniature: /live/api/* and /live/ws/* reach the
mock live routes while the mock control service says the live service runs (else 503 {"state"} / close 4502). `--open` skips the
sign-in; `--sim <state>` or /ui/?sim=<state> shows a lifecycle state (off, starting, waking, watching, ending, asleep, budget, setup,
stopping; real = the timers).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import datetime as dt
import json
import math
import pathlib
import random
import re
import secrets
import tempfile
import threading
import time
import types

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

import _path  # noqa: F401  (scripts put src/ on sys.path)
from secondlook.control import proxy as PX  # the control proxy's allowlist, for the new UI's /live/* routes
from secondlook.watch import camera_names as CN
from secondlook.watch import confirm as CONF
from secondlook.watch import face as FACE
from secondlook.watch import history as HIST
from secondlook.watch import live_server as LIVE
from secondlook.watch import memory as MEM
from secondlook.watch import notify as NT
from secondlook.watch import overlay as OVL
from secondlook.watch import plan as PLAN
from secondlook.watch import recipes as RECIPES
from secondlook.watch import routines as RT
from secondlook.watch import sensitivity as SENS
from secondlook.watch import speech, tts, web
from secondlook.watch import temporal as TM
from secondlook.watch import zones as ZN

KEY_COOKIE = "lvk"      # the cookie name of live_server.py
KEY_PAGE = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>SecondLook</title><body style='font:20px system-ui;background:#0e1116;color:#e6e9ef;padding:24px'>"
            "<h1>This link needs its access key</h1><p>Open the full link you were given (it ends with <code>?k=...</code>).</p>")
STATIC = pathlib.Path(__file__).resolve().parent.parent / "src" / "secondlook" / "watch" / "static"
APP_STATIC = STATIC.parent.parent / "control" / "static"      # T226: the app both the mock and lv-control serve
W, H = 960, 540
ALERT_EVERY_S = 8.0
MOCK_RATE_USD_H = 1.1      # the mock control service bills this much an hour (its status: spend.per_hour)
PHRASES = {
    "opens the door": "Is the person opening a door?",
    "drinks water": "Is the person drinking from a cup or bottle?",
    "uses a phone": "Is the person looking at or using a phone?",
    "waves": "Is the person waving a hand?",
}
SENTENCES = {
    "opens the door": "{who} pulls the door handle and steps through.",
    "drinks water": "{who} lifts a bottle and drinks from it.",
    "uses a phone": "{who} holds a phone in one hand and reads it.",
    "waves": "{who} raises a hand and waves toward the camera.",
}
MOCK_TRANSCRIPT = "Tell me when someone drinks."
COLORS = [(200, 160, 90), (120, 170, 210), (110, 190, 140)]    # BGR body colours
CAPTIONS = ["a person sitting at a desk", "a person walking", "a person holding a cup", "a person standing near the door",
            "a person typing on a laptop"]      # T199: what the mock's periodic captions say


CAPTION_JSON = {"a person sitting at a desk": ("sitting at a desk", "desk", "sitting"), "a person walking": ("walking", None, "walking"),
                "a person holding a cup": ("holding a cup", "cup", "standing"),
                "a person standing near the door": ("standing near the door", "door", "standing"),
                "a person typing on a laptop": ("typing on a laptop", "laptop", "sitting")}


def caption_fields(text: str) -> dict | None:
    """T202: the structured caption the real model returns ({"action", "object", "posture"}), parsed by the real `MEM.parse_caption`."""
    action, obj, posture = CAPTION_JSON[text]
    return MEM.parse_caption(json.dumps({"action": action, "object": obj, "posture": posture}))


def mock_model(system: str, user: str, schema: dict) -> str:
    """T199: the mock's stand-in for the resident model of the question box: a planner by rules that returns the JSON the real one does
    (the code behind it, validation, the query and the answer template, is the real one)."""
    u = user.lower()
    person = re.search(r"\bp\s?(\d+)\b", u)
    intent = "last" if re.search(r"\blast\b|\bwhen did\b", u) and not MEM.parse_relative(u) else "interval"
    clock = re.search(r"\b(\d{1,2}:\d{2})\b", u)
    t = {"kind": "none", "amount": None, "unit": None, "start": None, "end": None}
    if clock:
        t.update(kind="clock", start=clock.group(1))
        intent = "point" if " at " in u else intent
    elif "yesterday" in u or "today" in u:
        t.update(kind="day", amount=1 if "yesterday" in u else 0)
    verb = obj = None
    for phrase in PHRASES:
        v, o = MEM.parse_phrase(phrase)
        if MEM.keys_of(v, None)[0] in [MEM.stem(w) for w in re.findall(r"[a-z]+", u)]:
            verb, obj = v, o
    return json.dumps({"intent": intent, "person": f"P{person.group(1)}" if person else None, "verb": verb, "object": obj, "time": t})


class Instruct(BaseModel):
    text: str
    tz_offset_min: int | None = None


class TierBody(BaseModel):
    label: str
    tier: str


class RecipeApply(BaseModel):
    id: str
    rules: list[int] | None = None
    tz_offset_min: int | None = None


class Answer(BaseModel):
    yes: bool


class Remove(BaseModel):
    label: str


class Select(BaseModel):
    x: float | None = None
    y: float | None = None
    box: list[float] | None = None
    id: int | None = None
    t: float | None = None
    label: str | None = None
    disp_w: float | None = None
    disp_h: float | None = None


FILLERS = {"thank you", "thanks", "you", "okay", "ok", "hmm", "uh", "bye", "yes", "no"}


def transcript_kind(text: str) -> str:
    """T244 (C-34): the mock's label of a transcript, as the live server's (4.1 of docs/AUDIT_C_T240.md): question | unclear | instruction."""
    t = text.strip().lower().strip(" .!?")
    if MEM.is_question(text):
        return "question"
    if t in FILLERS or len(t.split()) < 2:
        return "unclear"
    return "instruction"


def iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def person_boxes(t: float) -> list[dict]:
    """Three people drifting left and right; boxes in frame pixels."""
    out = []
    for i in range(3):
        cx = W * (0.2 + 0.3 * i) + 70 * math.sin(t * (0.35 + 0.1 * i) + i * 2.0)
        bw, bh = 120 + 10 * i, 330 - 20 * i
        y2 = H - 40 + 8 * math.sin(t * 0.7 + i)
        out.append({"id": i + 1, "box": [round(cx - bw / 2, 1), round(y2 - bh, 1), round(cx + bw / 2, 1), round(y2, 1)],
                    "conf": round(0.8 + 0.1 * math.sin(t + i), 3)})
    return out


def visitor_box(t: float) -> list[float] | None:
    """T228: a fourth figure at the left edge that the tracker never gives an id (the overlay marks it "not tracked"); in view 10 s of every 20."""
    if (t % 20.0) >= 10.0:
        return None
    return [14.0, H - 40.0 - 280.0, 104.0, H - 40.0]


def figure(img: np.ndarray, box: list[float], body, head=(170, 190, 215), fill: int = -1) -> None:
    """One figure of the scene: a body and a head, drawn in `img` (also used to make the mask of a person)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(img, (x1 + 10, y1 + 60), (x2 - 10, y2), body, fill)
    cv2.circle(img, ((x1 + x2) // 2, y1 + 32), 30, head, fill)


def render(t: float, w: int = W, h: int = H) -> np.ndarray:
    """A plain synthetic scene (no overlays): a room, a door, three figures (and now and then a fourth that is not tracked)."""
    img = np.full((H, W, 3), (46, 42, 40), np.uint8)
    cv2.rectangle(img, (0, H - 70), (W, H), (60, 66, 72), -1)
    cv2.rectangle(img, (W - 190, 90), (W - 70, H - 70), (70, 90, 120), -1)
    cv2.circle(img, (W - 90, 300), 6, (190, 200, 210), -1)
    for p in person_boxes(t):
        figure(img, p["box"], COLORS[p["id"] - 1])
    vb = visitor_box(t)
    if vb is not None:
        figure(img, vb, (90, 100, 150), (150, 170, 195))
    cv2.putText(img, f"mock camera  t={t:6.1f}s", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
    return img if (w, h) == (W, H) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def jpeg(img: np.ndarray, q: int = 80) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


CAM_TINTS = [(0, 0, 0), (30, 10, -10), (-10, 20, 10), (10, -10, 30)]      # slots 1..3 look a little different from slot 0
CAM_DEFAULT_NAMES = ["Living room", "Kitchen", "Hall", "Front door"]


def render_cam(t: float, cam: int) -> np.ndarray:
    """The scene of camera slot `cam`: slot 0 is `render`; the others are the same room at another time, tinted and labelled."""
    if cam == 0:
        return render(t)
    img = render(t + 37.0 * cam).astype(np.int16) + np.array(CAM_TINTS[cam % 4], np.int16)
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.putText(img, f"camera {cam}", (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
    return img


def rule_level(r: dict) -> str:
    """A mock rule's alert level: its own (POST /api/rules/level), else from its words (as WatchItem.alert_level)."""
    return r.get("level") if r.get("level") in SENS.LEVELS else SENS.default_level(f"{r['label']} {r['question']}")


def rule_paused(r: dict, now: float | None = None) -> bool:
    return float(r.get("paused_until") or 0.0) > (time.time() if now is None else now)


def watch_entry(r: dict) -> dict:
    """A rule as the live state lists it (loop.state: label, question, scope, conditions with tier and level, paused_until)."""
    return {"label": r["label"], "question": r["question"], **({} if r["scope"] == "everyone" else {"scope": r["scope"]}),
            **({"tier": "balanced"} | r.get("cond", {})), "level": rule_level(r),
            **({"paused_until": r["paused_until"]} if rule_paused(r) else {})}


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


class MockLoop:
    """T228: the little of the watch loop that `overlay.DecisionBoard` reads (the rules, the proposer scores, the event state, the cutoff), made from the mock's own state."""

    attrib_thr = 0.8
    event_gap_s = 9.0

    def __init__(self, world: World) -> None:
        self.world = world
        self.hist: dict[str, list] = {}      # label -> [(window end, yes, no)]
        self.windows: list[dict] = []        # {"end", "qwen_s"}
        self._events: dict[str, dict] = {}   # label -> {"t_start", "t_end", "count"}

    @property
    def items(self) -> list:
        return [types.SimpleNamespace(label=r["label"], scope=r["scope"], question=r["question"]) for r in self.world.rules]

    def _rel(self) -> float:
        return self.world.now()


class World:
    """All mock state. Time-driven: every access first calls tick(), which creates the alerts that are due."""

    def __init__(self, seed: int = 157) -> None:
        self.rng = random.Random(seed)
        self.lock = threading.RLock()
        self.t0 = time.time()
        self.start_wall = self.t0
        self.focus: dict[str, int] = {"P1": 1, "P2": 2}              # label -> track id
        self.transcript = MOCK_TRANSCRIPT      # T192: what every push-to-talk recording is "heard" as
        self.speech: list[dict] = []           # T192: the recordings received (seq, mime, bytes, dur_ms)
        self.tts_s = 0.35                      # T235: seconds of the fake voice's tone (/api/tts)
        self.speech_dir: pathlib.Path | None = None      # T235: when set, each recording is saved there (<socket>-<seq>.<ext>)
        self.cam_frames = 0                    # T206: camera frames received on /ws/cam
        self.cam_last = -math.inf              # T232: monotonic time of the newest camera frame
        self.cam_times: collections.deque = collections.deque(maxlen=128)      # T235: the arrival times of the last camera frames
        self.cam_hello: dict | None = None     # T206: the last hello of a phone
        self.cams = [{"id": "mock-phone", "device": "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/12",
                      "active": True, "standby_since": None},
                     {"id": "mock-laptop", "device": "Chrome on Linux", "active": False, "standby_since": self.t0}]      # T207: two fake cameras
        self.cam_cmds: list[dict] = []         # T207: the camera_cmd messages the dashboard sent
        self.lost: set[str] = set()
        self.suggestion: dict | None = None
        self.next_suggest = 45.0
        self.lost_until = 0.0
        self.rules = [{"label": "opens the door", "question": PHRASES["opens the door"], "scope": "everyone"},
                      {"label": "drinks water", "question": PHRASES["drinks water"], "scope": "P1"},
                      {"label": "uses a phone", "question": PHRASES["uses a phone"], "scope": "everyone"}]
        self.windows: list[dict] = []
        self.n_windows = 0
        self.next_window = 0.0
        self.events: collections.deque = collections.deque(maxlen=300)
        self.seq = 0
        self.alerts: dict[str, dict] = {}
        self.order: list[str] = []
        self.n_alert = 0
        self.next_alert = 5.0
        self.next_check = 2.0
        self.loop = MockLoop(self)      # T228: what the decisions panel reads
        self.board = OVL.DecisionBoard(self.loop)
        self.plan = (self.next_alert, self.rules[0]["label"] if self.rules else None)      # (time, rule) of the next alert: its scores rise towards it
        self.next_prop = 1.0
        self.next_veto = 14.0
        self.updates: list[tuple[float, str, str | None]] = []      # (due, label, person): the "action goes on" events after an alert
        self.n_overlay = 0
        # T244: the app's address of the state (C-82; empty = not sent), the socket whose recording asked the last question (C-33), lens
        # messages seen (C-22), and a lost session: every /ws/events socket is accepted and closed with 4401 (C-77's loop on the mock)
        self.control_url = ""
        self.names: dict[str, str] = {}      # item 11: opt-in names (label -> name), in the state as the live server sends them
        self.consents: dict[str, dict] = {}  # name -> consent record ({"by", "date"}), kept with the name
        self.n_cams = 1                      # camera slots (--cams N): slot 0 is the scene above, slots 1.. have rules of their own
        self.cam_rules: dict[int, list] = {}
        self.cam_names: dict[str, str] = {}  # slot key -> name (POST /api/cameras/name)
        self.cam_paused: set[int] = set()
        self.watch_paused: dict[int, float] = {}      # slot -> wall time its "pause watching" ends (POST /api/cameras/pause)
        self._cam_frames: dict[int, tuple[int, bytes]] = {}
        self.dark_ok = False                 # item 5: "dark is normal" of the camera health
        self.asker_socket: str | None = None
        self.lens_changes = 0
        self.session_lost = False
        self.events_sockets = 0      # /ws/events sockets accepted (the C-77 check: a stale tab must not open 4 a second)
        self._mask_cache: dict[tuple, list] = {}
        self.confirm = {"held": 0, "sent": 0, "confirmed": 0, "vetoed": 0, "superseded": 0, "errors": 0, "abandoned": 0}
        self.sessions = self._seed_history()
        self.memory = MEM.MemoryStore(pathlib.Path(tempfile.mkdtemp(prefix="lv-mock-memory-")) / "memory.sqlite", tick_s=0.2,
                                      version="mock")
        self.asker = MEM.Asker(self.memory, mock_model)
        self._seed_memory()
        self.next_caption = 6.0
        self._frame_key = -1
        self._frame_jpg = b""

    # ---- history (sessions s1, s2 in the past; s3 is live)
    def _seed_history(self) -> list[dict]:
        rng = random.Random(1570)
        now = self.t0
        sess = []
        for n, (ago_h, dur_min, count, device) in enumerate([(52, 38, 14, "Pixel 8"), (27, 55, 11, "Pixel 8")], start=1):
            start = now - ago_h * 3600
            s = {"id": f"s{n}", "started": iso(start), "ended": iso(start + dur_min * 60), "device": device,
                 "rules": [{"label": k, "question": PHRASES[k], "scope": "everyone", "added": iso(start), "removed": None}
                           for k in list(PHRASES)[: 2 + n % 2]],
                 "stats": [{"t": 10 * i, "fps_in": round(rng.uniform(5.5, 7.5), 2), "rtt_ms": round(rng.uniform(60, 140), 1),
                            "window_s": round(rng.uniform(1.8, 2.6), 2)} for i in range(min(60, dur_min * 6))],
                 "alerts": []}
            for _ in range(count):
                off = rng.uniform(30, dur_min * 60 - 30)
                self._new_alert(s, start + off, scene_t=rng.uniform(0, 200), rng=rng,
                                rules=s["rules"], people=rng.choice([[], ["P1"], ["P1", "P2"]]))
            s["alerts"].sort(key=lambda a: a["wall"])
            sess.append(s)
        sess.append({"id": "s3", "started": iso(self.start_wall), "ended": None, "device": "Pixel 8", "rules": [], "stats": [], "alerts": []})
        for r in self.rules:
            sess[-1]["rules"].append({**r, "added": iso(self.start_wall), "removed": None})
        return sess

    def _remember(self, sess: dict, a: dict) -> None:
        """T199: an alert of the mock is a record of its person's memory (the real record builder)."""
        if not a.get("person"):
            return
        end = MEM.parse_time(a["wall"])
        offsets = [round(-4000 * (1 - i / 7)) for i in range(8)]
        self.memory.put_record(MEM.make_record(
            session=sess["id"], row=a["id"], person=a["person"], text=a["rule"], start_ms=end - 4000, end_ms=end,
            recorded_ms=min(end, MEM.now_ms()), confidence=a["confirm"]["p"], source="alert", version="mock",
            evidence={"alert_id": a["id"], "clip": f"clips/{sess['id']}/{a['id']}", "frame_offsets_ms": offsets}))

    def _seed_memory(self) -> None:
        rng = random.Random(1990)
        for sess in self.sessions[:-1]:
            for a in sess["alerts"]:
                self._remember(sess, a)
            t0 = MEM.parse_time(sess["started"])
            for who in ("P1", "P2"):
                at = t0 + 60_000
                for _ in range(7):      # episodes of 30-90 s, one caption every 6 s, then a break (the person is out of view)
                    text = rng.choice(CAPTIONS)
                    for k in range(rng.randint(5, 15)):
                        self.memory.observe_caption(session=sess["id"], person=who, text=text, t_ms=at + 6000 * k)
                    at += 6000 * 15 + rng.randint(60_000, 240_000)
        self.memory.flush(10)

    def _new_alert(self, sess: dict, wall: float, scene_t: float, rng: random.Random, rules: list[dict],
                   people: list[str]) -> dict:
        self.n_alert += 1
        rule = rng.choice(rules)
        scope = rule.get("scope", "everyone")
        person = scope if scope != "everyone" else (rng.choice(people) if people else None)
        p = round(rng.uniform(0.55, 0.9), 3)
        cp = round(min(0.99, p + rng.uniform(0.0, 0.1)), 3)
        who = person or "A person"
        gate = {"tier": "balanced", "min_p": 0.8, "path": "min_p" if cp >= 0.8 else "joint"}      # the gate the alert passed
        a = {"type": "alert", "id": f"a{self.n_alert}", "t": round(wall - self.start_wall, 2), "wall": iso(wall),
             "rule": rule["label"], "question": rule["question"], "scope": scope, "person": person, "p": p,
             "confirm": {"p": cp, "backend": "mock", "gate": gate}, "sentence": SENTENCES.get(rule["label"], "{who} does it.").format(who=who),
             "latency_s": round(rng.uniform(1.4, 6.0), 2), "session": sess["id"], "scene_t": scene_t,
             "thumb": f"/api/history/alerts/a{self.n_alert}/thumb.jpg",
             "rule_id": PLAN.rule_id(rule["question"], scope), "rating": None,
             "detail": {"p_yes": p, "confirm": {"p_x": cp, "p_y": None, "gate": gate}, "who_label": person}}
        self.alerts[a["id"]] = a
        sess["alerts"].append(a)
        self.order.append(a["id"])
        return a

    def public(self, a: dict) -> dict:
        return {k: v for k, v in a.items() if k not in ("session", "scene_t", "detail")}

    # ---- time-driven behaviour
    def now(self) -> float:
        return time.time() - self.t0

    def emit(self, e: dict) -> None:
        self.seq += 1
        self.events.append((self.seq, e))
        loop, label = self.loop, e.get("label")
        if e.get("type") == "alert":      # the loop's event state (T176), for the decisions panel
            loop._events[label] = {"t_start": e["t"], "t_end": e["t"], "count": 1}
        elif e.get("type") == "event_update" and label in loop._events:
            loop._events[label].update(t_end=e["t"], count=loop._events[label]["count"] + 1)
        self.board.observe({**e, "person": None} if e.get("type") == "alert" and e.get("scope") == "everyone" else e)

    def score(self, label: str, t: float) -> float:
        """T228: the mock's score of a rule at time `t`: low noise, rising to a high one around the rule's next alert."""
        ta, who = self.plan
        base = 0.1 + 0.07 * math.sin(t * 0.9 + len(label))
        spike = min(1.0, max(0.0, 1.6 * (1.0 - abs(t - ta) / 5.0))) if label == who else 0.0      # above the 0.8 cutoff within about 2.5 s of the alert
        return round(min(0.98, base + 0.82 * spike), 4)

    def tick(self) -> None:
        with self.lock:
            t = self.now()
            live = self.sessions[-1]
            while t >= self.next_window:
                self.n_windows += 1
                self.windows.append({"start": round(self.next_window, 2), "end": round(self.next_window + 2.2, 2), "seconds": 2.2})
                self.windows = self.windows[-20:]
                live["stats"].append({"t": int(self.next_window), "fps_in": round(self.rng.uniform(5.5, 7.5), 2),
                                      "rtt_ms": round(self.rng.uniform(60, 140), 1), "window_s": round(self.rng.uniform(1.8, 2.6), 2)})
                live["stats"] = live["stats"][-360:]
                self.next_window += 10.0
            while t >= self.next_check:
                for r in [r for r in self.rules if r["scope"] != "everyone"]:      # T228: the per-person check of every person rule, every 2 s
                    self.emit({"type": "person_check", "t": round(self.next_check - 4.0, 2), "t_end": round(self.next_check, 2), "rule": r["label"],
                               "person": r["scope"], "p_yes": self.score(r["label"], self.next_check),
                               "attrib_s": round(self.rng.uniform(0.35, 0.6), 3)})
                self.next_check += 2.0
            while t >= self.next_prop:      # T228: the proposer's score of every rule, every 2.2 s (a window)
                end = round(self.next_prop, 2)
                self.loop.windows = [*self.loop.windows[-20:], {"end": end, "qwen_s": round(self.rng.uniform(0.5, 0.9), 3)}]
                for r in self.rules:
                    n = 8
                    y = round(self.score(r["label"], self.next_prop) * n)
                    self.loop.hist[r["label"]] = [*self.loop.hist.get(r["label"], [])[-3:], (end, float(y), float(n - y))]
                self.next_prop += 2.2
            while t >= self.next_veto and self.rules:      # T228: now and then the confirm vetoes a candidate
                r = self.rules[int(self.next_veto) % len(self.rules)]
                low = int(self.next_veto) % 2 == 0
                self.emit({"type": "vetoed", "t": round(self.next_veto, 2), "label": r["label"], "person": None if r["scope"] == "everyone" else r["scope"],
                           "p_yes": 0.62, "p_x": 0.31 if low else 0.58, "p_y": None if low else 0.71, "opposite": None if low else "no " + r["label"],
                           "reason": "low_p_yes" if low else "opposite_higher", "delay_s": round(self.rng.uniform(0.9, 1.7), 2)})
                self.confirm["vetoed"] += 1
                self.next_veto += 13.0 + self.rng.uniform(-2.0, 2.0)
            for due in [u for u in self.updates if t >= u[0]]:      # the action of an alerted rule goes on (T176)
                self.updates.remove(due)
                self.emit({"type": "event_update", "t": round(due[0], 2), "label": due[1], "person": due[2], "count": 2, "p_yes": 0.9})
            while t >= self.next_caption:
                for who in self.focus:
                    text = CAPTIONS[(int(self.next_caption / 30) + self.focus[who]) % len(CAPTIONS)]
                    self.memory.observe_caption(session=live["id"], person=who, text=text, fields=caption_fields(text),
                                                t_ms=round((self.start_wall + self.next_caption) * 1000))
                self.next_caption += 6.0
            while t >= self.next_alert and self.rules:
                wall = self.start_wall + self.next_alert
                plan = next((r for r in self.rules if r["label"] == self.plan[1]), None) or self.rng.choice(self.rules)
                if rule_paused(plan):      # a snoozed rule is not watched: no alert (the live loop: _in_hours / _emit_alert)
                    self.next_alert += ALERT_EVERY_S
                    self.plan = (self.next_alert, self.rng.choice(self.rules)["label"])
                    continue
                a = self._new_alert(live, wall, scene_t=self.next_alert, rng=self.rng, rules=[plan], people=list(self.focus))
                self.confirm["sent"] += 1
                self.confirm["confirmed"] += 1
                self._remember(live, a)
                pub = self.public(a)
                scoped = plan["scope"] != "everyone"      # T228: the loop's alert carries the confirm's answer and its timing
                conf = {**pub["confirm"], "p_x": pub["confirm"]["p"], "delay_s": round(self.rng.uniform(0.9, 1.8), 2)}
                self.emit({**pub, "label": plan["label"], "confirm": conf, "level": rule_level(plan), "certainty": SENS.certainty(conf),
                           "t_emit": round(self.next_alert + 0.4, 2), "t_window_end": round(self.next_alert, 2),
                           "source": "person_check" if scoped else "proposer", **({"attrib_p": pub["p"], "attrib_s": 0.42} if scoped else {})})
                self.updates.append((self.next_alert + 3.0, plan["label"], None if not scoped else plan["scope"]))
                self.next_alert += ALERT_EVERY_S + self.rng.uniform(-1.5, 1.5)
                self.plan = (self.next_alert, self.rng.choice(self.rules)["label"])
            if self.lost and t >= self.lost_until and self.suggestion is None:
                self.lost.clear()
            if self.suggestion is None and t >= self.next_suggest and self.focus:
                lb = next(iter(self.focus))
                self.lost.add(lb)
                self.lost_until = t + 15
                self.suggestion = {"person": lb, "track_id": self.focus[lb], "score": round(self.rng.uniform(0.6, 0.9), 3)}
                self.emit({"type": "person_suggested", "t": round(t, 2), **self.suggestion})
                self.next_suggest = t + 60

    def events_since(self, seq: int) -> tuple[int, list[dict]]:
        with self.lock:
            out = [e for s, e in self.events if s > seq]
            return self.seq, out

    # ---- camera slots (--cams N): ?cam=<slot> on state, frame.jpg, instruct and rules/*
    def set_cams(self, n: int) -> None:
        """--cams N: N camera slots; with more than one, each slot gets a name (slot 0 keeps its device name until one is given)."""
        with self.lock:
            self.n_cams = max(1, min(4, int(n)))
            if self.n_cams > 1:
                self.cam_names = {str(k): CAM_DEFAULT_NAMES[k] for k in range(1, self.n_cams)}

    def check_cam(self, cam: int) -> int:
        if not 0 <= cam < self.n_cams:
            raise HTTPException(404, "no such camera")
        return cam

    def rules_of(self, cam: int = 0) -> list[dict]:
        if cam == 0:
            return self.rules
        return self.cam_rules.setdefault(cam, [{"label": "someone falls", "question": "Is someone falling?", "scope": "everyone"}])

    def set_rules(self, cam: int, rules: list[dict]) -> None:
        if cam == 0:
            self.rules = rules
        else:
            self.cam_rules[cam] = rules

    def slots(self) -> list[dict]:
        """GET /api/cameras: one entry per camera slot."""
        out = []
        for k in range(self.n_cams):
            dev = self.camera()["device"] if k == 0 else ["Android phone", "iPhone", "lv-bridge (IP camera)"][(k - 1) % 3]
            until = self.watch_paused.get(k) or 0.0
            until = until if until > time.time() else None
            out.append({"slot": k, "name": self.cam_names.get(str(k), ""), "device": dev, "connected": True,
                        "paused": k in self.cam_paused or until is not None, "paused_until": until, "offline_since": None,
                        "last_frame_age_s": 0.2, "n_rules": len(self.rules_of(k))})
        return out

    def state(self, cam: int = 0) -> dict:
        self.tick()
        with self.lock:
            t = self.now()
            tr = {"t": round(t, 3), "w": W, "h": H, "persons": [{**p, "label": f"P{p['id']}"} for p in person_boxes(t)]}      # T192: the server's names
            watch = [watch_entry(r) for r in self.rules_of(cam)]
            focus = {"people": [{"label": lb, "track_id": tid, "lost": lb in self.lost} for lb, tid in self.focus.items()],
                     "selected": None, "lost_s": 5.0, "suggestion": self.suggestion}
            return {"tracks": tr, "focus": focus, "confirm": {**self.confirm, "pending": 0, "backend_calls": self.confirm["sent"]},
                    "t": round(t, 3), "watch": watch, "decide": None, "windows": list(self.windows), "n_windows": self.n_windows,
                    "window_period_s": 2.2, "window_seconds_median": 2.2, "plan_seconds": [0.8, 0.9],
                    "camera": self.camera(), "cameras": self.cameras(), "n_alerts": len(self.sessions[-1]["alerts"]),
                    "stt": True, "camera_health": {"state": "ok", "since_s": 0.0, "dark_ok": self.dark_ok, "detail": ""},
                    "faces": {"retention": "week", "counts": {}, "people": len(self.names), "persisted": False, "names": dict(self.names),
                              "named": sorted(self.names.values()),
                              "people_named": [{"name": n, "label": lb, "consent": self.consents.get(n)}
                                               for lb, n in sorted(self.names.items(), key=lambda kv: kv[1])]},
                    "camera_names": dict(self.cam_names), **({"cam": cam} if self.n_cams > 1 else {}),
                    **({"control_url": self.control_url} if self.control_url else {})}

    def mask_poly(self, track_id: int, t: float) -> list | None:
        """T228: the outline of a person's mask at time `t`, made the way the cloud makes it (`confirm.mask_polygon` of a bool mask)."""
        key = (track_id, round(t * 4))
        if key not in self._mask_cache:
            box = next((p["box"] for p in person_boxes(t) if p["id"] == track_id), None)
            m = np.zeros((H, W, 3), np.uint8)
            if box is not None:
                figure(m, box, (255, 255, 255), (255, 255, 255))
            self._mask_cache = {k: v for k, v in self._mask_cache.items() if k[1] >= key[1] - 8}
            self._mask_cache[key] = [[round(x), round(y)] for x, y in CONF.mask_polygon(m[:, :, 0] > 0) or []]
        return self._mask_cache[key] or None

    def overlay(self) -> dict:
        """T228: the overlay message of the live server (overlay.OverlayBuilder) for the frame a moment ago: tracks, the masks of the selected
        people (a little older than the frame, like SAM's), and the figure the tracker does not follow."""
        self.tick()
        with self.lock:
            t = math.floor((self.now() - 0.25) * 10) / 10      # the frame time of /api/frame.jpg (tenths of a second), one tracker step ago
            persons = person_boxes(t)
            active = {tid: lb for lb, tid in self.focus.items() if lb not in self.lost}
            masks = []
            for i, (tid, lb) in enumerate(sorted(active.items())):
                tm = t - 0.4 - 0.1 * i
                poly = self.mask_poly(tid, tm)
                if poly:
                    masks.append({"label": lb, "id": tid, "age_ms": round((t - tm) * 1000), "score": round(0.93 - 0.02 * i, 3), "poly": poly})
            fresh = {m["id"] for m in masks}
            vb = visitor_box(t)
            self.n_overlay += 1
            return {"type": "overlay", "n": self.n_overlay, "t": round(t, 3), "w": W, "h": H,
                    "tracks": [{"id": p["id"], "label": f"P{p['id']}", "box": [round(v) for v in p["box"]], "selected": p["id"] in active, "fresh": p["id"] in fresh}
                               for p in persons],
                    "masks": masks, "untracked": [] if vb is None else [[round(v) for v in vb]]}

    def decision_rows(self) -> list[dict]:
        """T228: every row of the decisions panel now."""
        self.tick()
        return self.board.snapshot()

    def tracks_message(self) -> dict:
        """T244 (C-76): the live server's per-frame tracker message for the frame on screen now (the frame time of /api/frame.jpg)."""
        t = math.floor(self.now() * 10) / 10
        return {"type": "tracks", "t": round(t, 3), "w": W, "h": H,
                "persons": [{"id": p["id"], "label": f"P{p['id']}", "box": [round(v, 1) for v in p["box"]]} for p in person_boxes(t)]}

    def cam_fps(self, window_s: float = 2.0) -> float | None:
        """T235: frames a second a camera page sent over the last `window_s` (the live server's fps_in), None when none came."""
        now = time.monotonic()
        n = sum(1 for t in list(self.cam_times) if now - t <= window_s)
        return round(n / window_s, 2) if n else None

    def camera(self) -> dict:      # T204: a cut-off user agent for the phone; the tile shows "Android phone"
        fps = self.cam_fps()      # T235: the real rate while a camera page streams to the mock, else the scene's
        fin = fps if fps is not None else round(6.2 + 0.8 * math.sin(self.now() / 5), 2)
        # T244 (C-88): the rates of the live server (T238), so the health cells show real-looking numbers on the mock
        rates = {"camera_fps": fin, "tracker_fps": round(min(16.0, fin), 1), "mask_fps": round(min(9.4, fin), 1), "ai_checks_per_s": 3.0}
        return {"connected": True, "fps_in": fin, "paused": self.cams[0].get("paused", False), "rates": rates,
                "rtt_ms": round(90 + 25 * math.sin(self.now() / 3), 1), "device": next(c["device"] for c in self.cams if c["active"])}

    def add_speech(self, socket: str, hdr: dict, audio: bytes) -> None:
        """T192: a push-to-talk recording arrived on /ws/<socket>; T235: saved to `speech_dir` when that is set (the audio check)."""
        row = {"socket": socket, "seq": hdr["seq"], "mime": hdr["mime"], "bytes": len(audio), "dur_ms": hdr["dur_ms"], "t": time.time()}
        if self.speech_dir is not None:
            ext = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/wav": "wav"}.get(hdr["mime"], "bin")
            path = self.speech_dir / f"{socket}-{hdr['seq']}-{len(self.speech)}.{ext}"
            path.write_bytes(audio)
            row["path"] = str(path)
        self.speech.append(row)
        self.asker_socket = socket      # T244 (C-33): a question in this recording is answered on this socket

    def set_paused(self, paused: bool) -> None:
        """T213 (A18): the phone page says it is hidden; the state shows it as paused."""
        with self.lock:
            self.cams[0]["paused"] = paused

    def cameras(self) -> list[dict]:
        """T207: the live server's list: id, device, active, fps, last_frame_age_s (a standby camera sends nothing, its age grows)."""
        with self.lock:
            return [{"id": c["id"], "device": c["device"], "active": c["active"], "paused": c.get("paused", False),
                     "fps": round(6.2 + 0.8 * math.sin(self.now() / 5), 1) if c["active"] else 0.0,
                     "last_frame_age_s": 0.1 if c["active"] else round(time.time() - (c["standby_since"] or self.t0), 2)} for c in self.cams]

    def use_camera(self, cid: str) -> bool:
        with self.lock:
            if cid not in {c["id"] for c in self.cams}:
                return False
            for c in self.cams:
                was = c["active"]
                c["active"] = c["id"] == cid
                if was and not c["active"]:
                    c["standby_since"] = time.time()
            return True

    # ---- frames
    def frame(self, cam: int = 0) -> tuple[bytes, float]:
        t = self.now()
        k = int(t * 10)
        if cam:
            with self.lock:
                got = self._cam_frames.get(cam)
                if got is None or got[0] != k:
                    got = self._cam_frames[cam] = (k, jpeg(render_cam(t, cam)))
                return got[1], k / 10
        with self.lock:
            if k != self._frame_key:
                self._frame_jpg, self._frame_key = jpeg(render(t)), k
            return self._frame_jpg, k / 10

    def alert_frames(self, a: dict) -> list[bytes]:
        return [jpeg(render(a["scene_t"] - 1.4 + 0.2 * k)) for k in range(8)]

    # ---- people and rules
    def next_label(self) -> str:
        for i in range(1, 5):
            if f"P{i}" not in self.focus:
                return f"P{i}"
        raise HTTPException(400, "four people are selected already")

    def select(self, b: Select) -> dict:
        self.tick()
        with self.lock:
            persons = person_boxes(self.now())
            if b.disp_w and b.disp_h:
                fx, fy = W / b.disp_w, H / b.disp_h
            else:
                fx = fy = 1.0
            hit = None
            if b.id is not None:
                hit = next((p for p in persons if p["id"] == b.id), None)
            elif b.box is not None and len(b.box) == 4:
                bx = [b.box[0] * fx, b.box[1] * fy, b.box[2] * fx, b.box[3] * fy]
                best = max(persons, key=lambda p: iou(bx, p["box"]))
                hit = best if iou(bx, best["box"]) > 0.05 else None
            elif b.x is not None and b.y is not None:
                x, y = b.x * fx, b.y * fy
                hit = next((p for p in persons if p["box"][0] <= x <= p["box"][2] and p["box"][1] <= y <= p["box"][3]), None)
            else:
                raise HTTPException(400, "give x and y, a box, or an id")
            if hit is None:
                raise HTTPException(400, "no person there")
            for lb, tid in self.focus.items():
                if tid == hit["id"]:
                    return {"person": lb, "track_id": tid}
            label = b.label or self.next_label()
            self.focus[label] = hit["id"]
            self.emit({"type": "person_selected", "t": round(self.now(), 2), "person": label, "track_id": hit["id"]})
            return {"person": label, "track_id": hit["id"]}

    def remove(self, label: str) -> dict:
        with self.lock:
            if label not in self.focus:
                raise HTTPException(400, f"{label} is not selected")
            del self.focus[label]
            self.lost.discard(label)
            self.rules = [r for r in self.rules if r["scope"] != label]
            if self.suggestion and self.suggestion["person"] == label:
                self.suggestion = None
            return {"removed": label}

    def remove_rule(self, label: str, cam: int = 0) -> dict:
        """T159: POST /api/rules/remove, the Remove button of the rules table."""
        with self.lock:
            rules = self.rules_of(cam)
            if not any(r["label"] == label for r in rules):
                raise HTTPException(404, f"no rule {label!r}")
            self.set_rules(cam, [r for r in rules if r["label"] != label])
            for r in self.sessions[-1]["rules"] if cam == 0 else []:
                if r["label"] == label and r["removed"] is None:
                    r["removed"] = iso(time.time())
            self.emit({"type": "rule_removed", "t": round(self.now(), 2), "label": label, **self.cam_field(cam)})
            return {"removed": label}

    def cam_field(self, cam: int) -> dict:
        return {"cam": cam} if self.n_cams > 1 else {}

    def rule(self, label: str, cam: int = 0) -> dict:
        r = next((r for r in self.rules_of(cam) if r["label"] == label), None)
        if r is None:
            raise HTTPException(404, f"no rule {label!r}")
        return r

    def set_tier(self, label: str, tier: str, cam: int = 0) -> dict:
        """POST /api/rules/tier, the tier menu of the rules table."""
        if tier not in SENS.TIER_NAMES:
            raise HTTPException(400, f"tier must be one of {', '.join(SENS.TIER_NAMES)}")
        with self.lock:
            self.rule(label, cam).setdefault("cond", {})["tier"] = tier
            self.emit({"type": "rule_tier", "t": round(self.now(), 2), "label": label, "tier": tier, **self.cam_field(cam)})
            return {"label": label, "tier": tier}

    def set_level(self, label: str, level: str, cam: int = 0) -> dict:
        """POST /api/rules/level (loop.set_level)."""
        if level not in SENS.LEVELS:
            raise HTTPException(400, f"level must be one of {', '.join(SENS.LEVELS)}")
        with self.lock:
            self.rule(label, cam)["level"] = level
            self.emit({"type": "rule_level", "t": round(self.now(), 2), "label": label, "level": level, **self.cam_field(cam)})
            return {"label": label, "level": level}

    def set_pause(self, label: str, until: float, cam: int = 0) -> dict:
        """POST /api/rules/pause (loop.set_pause): `until` wall seconds, 0 resumes."""
        with self.lock:
            r = self.rule(label, cam)
            r["paused_until"] = until if until > time.time() else 0.0
            self.emit({"type": "rule_paused", "t": round(self.now(), 2), "label": label, "paused_until": r["paused_until"] or None,
                       **self.cam_field(cam)})
            return {"label": label, "paused_until": r["paused_until"] or None}

    def answer(self, yes: bool) -> dict:
        with self.lock:
            s = self.suggestion
            if s is None:
                raise HTTPException(409, "no suggestion is open")
            self.suggestion = None
            if yes:
                self.lost.discard(s["person"])
            self.emit({"type": "person_resumed" if yes else "person_suggestion_rejected", "t": round(self.now(), 2),
                       "person": s["person"], "track_id": s["track_id"], "via": "click"})
            return {"person": s["person"], "track_id": s["track_id"], "answer": "yes" if yes else "no"}

    def instruct(self, text: str, cam: int = 0) -> dict:
        text = text.strip()
        if not text:
            raise HTTPException(400, "empty instruction")
        if MEM.is_question(text):      # T199: "what did P2 do ...": answered from the person memory, as a spoken reply
            try:
                res = self.asker.ask(text)
                ev = {"answer": res["answer"], "say": res["spoken"], "observed": res["observed"], "n": len(res["rows"])}
            except MEM.AskError as e:
                ev = {"answer": str(e), "say": str(e), "observed": False, "n": 0}
            self.emit({"type": "memory_answer", "t": round(self.now(), 2), "question": text, **ev})
            return {"queued": text, "kind": "question"}      # T244 (C-33): the page shows "Asking: ..."
        with self.lock:
            try:
                rd = self.read(text, cam)
            except PLAN.PlanError as e:
                err = str(e)
                self.emit({"type": "plan_error", "t": round(self.now(), 2), "text": text, "error": err, "say": err, "steps": [],
                           **self.cam_field(cam)})
                return {"queued": text}
            scope, text, label = rd["scope"], rd["text"], rd["label"]
            if scope != "everyone" and scope not in self.focus:
                self.focus[scope] = int(scope[1:])      # T192: a person in view named by label is selected by the instruction
                self.emit({"type": "person_selected", "t": round(self.now(), 2), "person": scope, "track_id": int(scope[1:])})
            rules = self.rules_of(cam)
            if rd["mode"] == "remove":                 # how the dashboard removes a rule
                self.set_rules(cam, [r for r in rules if not (r["label"] == label and r["scope"] == scope)])
                self.emit({"type": "instruction", "t": round(self.now(), 2), "text": text, "mode": "remove", "labels": [label],
                           **self.cam_field(cam)})
                return {"queued": text}
            cond = rd["cond"]
            if not any(r["label"] == label and r["scope"] == scope for r in rules):
                rules.append({"label": label, "question": f"Is the person {label}?", "scope": scope, "cond": cond})
                if cam == 0:
                    self.sessions[-1]["rules"].append({"label": label, "question": f"Is the person {label}?", "scope": scope,
                                                       "added": iso(time.time()), "removed": None})
            new = next(r for r in self.rules_of(cam) if r["label"] == label and r["scope"] == scope)
            self.emit({"type": "instruction", "t": round(self.now(), 2), "text": text, "mode": "add", "labels": [label],
                       "conditions": {label: {**cond, "level": rule_level(new)}}, "time_notes": rd["time_notes"], **self.cam_field(cam)})
            return {"queued": text}

    def read(self, text: str, cam: int = 0) -> dict:
        """The mock's reading of an instruction (the live loop's `interpret`, in miniature): scope, mode, label, conditions and the time
        notes. Nothing changes. Raises PlanError (a person who is not in view, a rule to stop that does not exist)."""
        scope = "everyone"
        head, sep, rest = text.partition(":")
        if sep and re.fullmatch(r"P\d+", head.strip()):
            scope, text = head.strip(), rest.strip()
        elif (m := re.search(r"\bP(\d+)\b", text)):      # T192: "Watch P1 for walking."
            scope = f"P{m.group(1)}"
        if scope != "everyone" and scope not in self.focus and not any(p["id"] == int(scope[1:]) for p in person_boxes(self.now())):
            raise PLAN.PlanError(f"No {scope} selected. Tap a person first.")      # T192: nobody is called that
        if text.lower().startswith("stop watching "):
            gone = text[len("stop watching "):].strip().lower()
            if not any(r["label"] == gone and r["scope"] == scope for r in self.rules_of(cam)):
                raise PLAN.PlanError(f"nothing on the watch list matches {[gone]}")
            return {"scope": scope, "text": text, "mode": "remove", "label": gone, "cond": {}, "time_notes": []}
        tm = TM.parse_temporal(text)      # the time clauses and the tier, as the live loop reads them
        cond = {"tier": SENS.suggest_tier(text), **({"hold_s": tm.hold_s} if tm.hold_s else {}),
                **({"absent_s": tm.absent_s, "absent_kind": tm.absent_kind or "person"} if tm.absent_s else {}),
                **({"hours": [list(h) for h in tm.hours]} if tm.hours else {})}
        short = SENS.strip_cues(tm.text) or text
        label = re.sub(r"^(?:please )?(?:tell|notify|alert|warn) me (?:when|if) ", "", short.lower()).removeprefix("someone ").strip(" .") or text
        zone = next((z for z in re.findall(r"\b(?:in|into|enters?|leaves?) the ([a-z ]{1,24}?) zone\b", text.lower())), "")
        return {"scope": scope, "text": text, "mode": "add", "label": label, "cond": {**cond, **({"zone": zone} if zone else {})},
                "time_notes": tm.notes}

    def preview(self, text: str, cam: int = 0) -> dict:
        """POST /api/instruct/preview: {mode, rules: [{label, question, scope, tier, level, conditions, zone}], notes, time_notes}."""
        text = text.strip()
        if not text:
            raise HTTPException(400, "empty instruction")
        if MEM.is_question(text):
            return {"mode": "question", "rules": [], "notes": [], "time_notes": []}
        with self.lock:
            try:
                rd = self.read(text, cam)
            except PLAN.PlanError as e:
                raise HTTPException(400, str(e)) from e
            if rd["mode"] == "remove":
                r = next(r for r in self.rules_of(cam) if r["label"] == rd["label"] and r["scope"] == rd["scope"])
                rules = [{"label": r["label"], "question": r["question"], "scope": r["scope"], "tier": (r.get("cond") or {}).get("tier", "balanced"),
                          "level": rule_level(r), "conditions": {**({"tier": "balanced"} | r.get("cond", {})), "level": rule_level(r)}, "zone": ""}]
            else:
                q = f"Is the person {rd['label']}?"
                lv = rule_level({"label": rd["label"], "question": q})
                rules = [{"label": rd["label"], "question": q, "scope": rd["scope"], "tier": rd["cond"]["tier"], "level": lv,
                          "conditions": {**rd["cond"], "level": lv}, "zone": rd["cond"].get("zone", "")}]
            return {"mode": rd["mode"], "rules": rules, "notes": [], "time_notes": rd["time_notes"]}

    # ---- history queries
    def session_row(self, s: dict) -> dict:
        return {"id": s["id"], "started": s["started"], "ended": s["ended"], "device": s["device"], "n_alerts": len(s["alerts"])}

    def summary(self, days: int) -> dict:
        self.tick()
        with self.lock:
            lo = time.time() - days * 86400
            al = [a for s in self.sessions for a in s["alerts"]
                  if dt.datetime.fromisoformat(a["wall"]).timestamp() >= lo]
            per_rule = collections.Counter(a["rule"] for a in al)
            per_person = collections.Counter(a["person"] or "unassigned" for a in al)
            per_hour = collections.Counter(a["wall"][:13] + ":00:00Z" for a in al)
            lat = [a["latency_s"] for a in al if a["latency_s"] is not None]
            return {"days": days, "n_alerts": len(al), "n_sessions": len(self.sessions),
                    "per_rule": [{"rule": k, "count": v} for k, v in per_rule.most_common()],
                    "per_person": [{"person": k, "count": v} for k, v in per_person.most_common()],
                    "per_hour": [{"hour": k, "count": per_hour[k]} for k in sorted(per_hour)],
                    "latency": {"p50": percentile(lat, 0.5), "p95": percentile(lat, 0.95), "n": len(lat)}}


APP_CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; manifest-src 'self'; "
           "worker-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
APP_HEADERS = {"Cache-Control": "no-store", "Content-Security-Policy": APP_CSP, "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
               "Permissions-Policy": "camera=(self), microphone=(self)", "X-Content-Type-Options": "nosniff"}
APP_TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".webmanifest": "application/manifest+json",
             ".svg": "image/svg+xml", ".png": "image/png"}
SETUP_STEPS = [("secrets", "Secrets"), ("volumes", "Storage"), ("restore", "Restore models"), ("images", "Build images"),
               ("deploy", "Deploy live app"), ("tests", "Run unit tests"), ("cleanup", "Stop containers")]
WARM_TOTAL = 5


class Control:
    """T226: a mock of the lv-control API of docs/CONTROL_APP_DESIGN.md (T225 builds the real one): cookie session with CSRF, a
    rate limit on the key, the account, Setup and Start as timed state machines (`step_s` seconds per step), SSE lines, an audit log.
    Fake credentials: any token id `ak-...` with a secret `as-...`, any Hugging Face token `hf_...`. Nothing leaves the process."""

    def __init__(self, key: str = "mock-key", step_s: float = 1.2, clock=time.time, status_csrf: bool = True) -> None:
        self.key, self.step_s, self.clock = key, step_s, clock
        self.status_csrf = status_csrf      # T232: False = the lv-control before T232 (status without the token: the app must use /api/c/me)
        self.min_containers = 0      # T232: what Start (1) and Stop (0) set on lv-live, as runner.py does
        self.sessions: dict[str, str] = {}       # session id -> CSRF token
        self.tries: list[float] = []
        self.locked_until = 0.0
        self.account: dict | None = None
        self.hf_ok = False
        self.setup_t0: float | None = None
        self.setup_done = False
        self.live_t0: float | None = None
        self.minutes = 60
        self.stopped_at: float | None = None
        self.events: list[dict] = []            # every line, each with a `seq`; `op_from` is where the current operation starts
        self.seq = 0
        self.op_from = 0
        self.audit: list[dict] = []
        self.used = 0.34
        self.lock = threading.Lock()
        self.budget = 30.0
        self.idle_min = 0
        self.stop_reason: str | None = None
        self.pair_codes: dict[str, float] = {}      # one-time code -> expiry (POST /api/c/pair, /api/c/pair/claim)
        self.sim: str | None = None      # the new UI's lifecycle states without waiting for the timers (SIM_STATES); None = the timers
        self.open = False                # every request has a session (screenshots and browser checks without signing in)

    def open_up(self) -> None:
        """No sign-in needed (session "open", CSRF "open-csrf"), the account connected and Setup done."""
        self.open = True
        self.sessions.setdefault("open", "open-csrf")
        self.account = self.account or {"workspace": "mock-workspace", "hint": "1234"}
        self.setup_done = True

    def running(self) -> bool:
        """The live service answers (what the control proxy checks before it forwards)."""
        if self.sim is not None:
            return self.sim in ("watching", "ending", "waking")
        return self.state()[0] in ("ready", "warming")

    def emit(self, e: dict) -> None:
        self.events.append({**e, "seq": self.seq})
        self.seq += 1

    def begin(self, first: list[dict]) -> None:
        self.op_from = self.seq
        for e in first:
            self.emit(e)

    def current(self) -> list[dict]:
        return [e for e in self.events if e["seq"] >= self.op_from]

    def log(self, what: str, result: str = "ok") -> None:
        self.audit.append({"t": self.clock(), "who": "owner", "what": what, "result": result})
        del self.audit[:-100]

    # ---- login and sessions
    def login(self, key: str) -> tuple[int, dict, str | None]:
        now = self.clock()
        if now < self.locked_until:
            return 429, {"detail": "locked"}, None
        self.tries = [t for t in self.tries if now - t < 60] + [now]
        if len(self.tries) > 5:
            self.locked_until = now + 900
            self.log("login", "locked")
            return 429, {"detail": "locked"}, None
        if not secrets.compare_digest(key.encode(), self.key.encode()):
            self.log("login", "wrong key")
            return 401, {"detail": "wrong key"}, None
        sid, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        self.sessions[sid] = csrf
        self.log("login")
        return 200, {"ok": True, "csrf": csrf}, sid

    def check(self, request: Request, post: bool) -> str:
        sid = request.cookies.get("lvs")
        if sid not in self.sessions and self.open:
            sid = "open"
            self.sessions.setdefault("open", "open-csrf")
        if sid not in self.sessions:
            raise HTTPException(401, "sign in")
        if post and not secrets.compare_digest(request.headers.get("x-lv-csrf", "").encode(), self.sessions[sid].encode()):
            raise HTTPException(403, "bad CSRF token")
        return sid

    # ---- the two timed operations
    def tick(self) -> None:
        now = self.clock()
        if self.setup_t0 is not None and not self.setup_done:
            n = int((now - self.setup_t0) / self.step_s)
            done = [e for e in self.current() if e.get("type") == "step" and e["state"] == "done"]
            for i in range(len(done), min(n, len(SETUP_STEPS))):
                sid, label = SETUP_STEPS[i]
                self.emit({"type": "step", "id": sid, "state": "done", "label": label})
                self.emit({"type": "line", "text": f"{label}: done"})
                if i + 1 < len(SETUP_STEPS):
                    self.emit({"type": "step", "id": SETUP_STEPS[i + 1][0], "state": "running"})
            if n >= len(SETUP_STEPS):
                self.setup_done = True
                self.emit({"type": "line", "text": "612 passed, 0 failed"})
        if self.live_t0 is not None:
            el = now - self.live_t0
            if el >= self.minutes * 60:
                self.stop()
            elif self.state()[0] == "ready" and not any(e.get("type") == "ready" for e in self.current()):
                self.emit({"type": "step", "id": "ready", "state": "done"})
                self.emit({"type": "line", "text": "The live system answers its ready check"})
                self.emit({"type": "ready"})
            elif self.state()[0] == "warming":
                w = self.warm()
                if not any(e.get("text") == f"Warm {w} of {WARM_TOTAL}" for e in self.current()) and w:
                    self.emit({"type": "step", "id": "warm", "state": "running"})
                    self.emit({"type": "line", "text": f"Warm {w} of {WARM_TOTAL}"})

    def warm(self) -> int:
        el = self.clock() - (self.live_t0 or 0) - self.step_s
        return max(0, min(WARM_TOTAL, int(el / self.step_s)))

    def state(self) -> tuple[str, int]:
        if self.live_t0 is None:
            return "stopped", 0
        el = self.clock() - self.live_t0
        if el < self.step_s:
            return "starting", 0
        if self.warm() < WARM_TOTAL:
            return "warming", self.warm()
        return "ready", WARM_TOTAL

    def stop(self) -> None:
        if self.live_t0 is not None:
            self.used += (self.clock() - self.live_t0) / 3600 * MOCK_RATE_USD_H
        self.live_t0 = None
        self.min_containers = 0
        self.log("stop", "min_containers=0")

    def status(self, csrf: str) -> dict:
        self.tick()
        st, w = self.state()
        acc = self.account
        until = (self.live_t0 + self.minutes * 60) if self.live_t0 else None
        used = self.used + ((self.clock() - self.live_t0) / 3600 * MOCK_RATE_USD_H if self.live_t0 else 0)
        setup = "running" if self.setup_t0 is not None and not self.setup_done else "done" if self.setup_done else "none"
        out = self._status(csrf, st, w, acc, until, used, setup)
        out["live"]["stop_reason"] = self.stop_reason if st == "stopped" else None
        out["idle_sleep"] = {"minutes": self.idle_min}
        out["spend"]["budget"] = self.budget
        return self.simulate(out) if self.sim else out

    def simulate(self, out: dict) -> dict:
        """The lifecycle state `self.sim` (SIM_STATES) over a real status, for the new UI's screens."""
        now, s, live = self.clock(), self.sim, out["live"]
        live.update({"state": "stopped", "until": None, "warm": None, "url": None, "stop_reason": None, "woke": False})
        if s == "setup":
            out["account"]["verified"], out["setup"]["state"] = False, "none"
        elif s == "starting":
            live["state"] = "starting"
        elif s == "waking":
            live.update({"state": "warming", "woke": True, "warm": {"done": 2, "total": WARM_TOTAL}})
        elif s in ("watching", "ending"):
            live.update({"state": "ready", "until": now + (3 * 3600 if s == "watching" else 12 * 60), "url": "/dash"})
        elif s == "stopping":
            live["state"] = "stopping"
        elif s == "asleep":
            live["stop_reason"] = "idle"
            out["idle_sleep"] = {"minutes": self.idle_min or 30}
        elif s == "budget":
            live["stop_reason"] = "budget"
            out["spend"].update({"left": 0.0, "used": self.budget})
        if s != "setup":
            out["account"]["verified"], out["setup"]["state"] = True, "done"
        return out

    def _status(self, csrf: str, st: str, w: int, acc: dict | None, until: float | None, used: float, setup: str) -> dict:
        return {**({"csrf": csrf} if self.status_csrf else {}),
                "account": {"workspace": acc["workspace"] if acc else None, "token_hint": acc["hint"] if acc else None, "verified": bool(acc),
                            "hf_ok": self.hf_ok},
                "setup": {"state": setup, "last_run": self.setup_t0 if self.setup_done else None,
                          "tests": {"passed": 612, "failed": 0} if self.setup_done else {"passed": 0, "failed": 0}},
                "live": {"state": st, "ready_at": None, "url": "/dash" if st == "ready" else None, "until": until,
                         "warm": {"done": w, "total": WARM_TOTAL} if st == "warming" else None},
                "spend": {"used": round(used, 4), "left": round(self.budget - used, 4), "per_hour": MOCK_RATE_USD_H}}


SIM_STATES = ("off", "starting", "waking", "watching", "ending", "asleep", "budget", "setup", "stopping")
UI_STATIC = APP_STATIC / "ui"      # the new UI (docs/UI_REDESIGN.md section 12), served at /ui/ as lv-control does
UI_TYPES = {**APP_TYPES, ".json": "application/json", ".woff2": "font/woff2", ".webp": "image/webp", ".ico": "image/x-icon"}
UI_HEADERS = {**APP_HEADERS, "Content-Security-Policy": APP_CSP.replace("img-src 'self' data:", "img-src 'self' data: blob:")
              + "; media-src 'self' blob:"}


def add_ui_routes(app: FastAPI, ctl: Control) -> None:
    """The new UI at /ui/ (a path without a suffix is a client route: index.html). `?sim=<state>` on any /ui/ page sets the mock's
    lifecycle state (SIM_STATES, or "real" for the timers)."""
    @app.get("/ui", include_in_schema=False)
    def ui_root() -> RedirectResponse:
        return RedirectResponse("/ui/", status_code=307)

    @app.get("/ui/", include_in_schema=False)
    @app.get("/ui/{name:path}", include_in_schema=False)
    def ui_file(request: Request, name: str = "") -> Response:
        sim = request.query_params.get("sim")
        if sim in SIM_STATES:
            ctl.sim = sim
        elif sim == "real":
            ctl.sim = None
        rel = pathlib.PurePosixPath(name or "index.html")
        if not rel.suffix:
            rel = pathlib.PurePosixPath("index.html")
        path = (UI_STATIC / rel).resolve()
        if UI_STATIC.resolve() not in path.parents or not path.is_file() or path.suffix not in UI_TYPES:
            raise HTTPException(404, "not found")
        return FileResponse(path, media_type=UI_TYPES[path.suffix], headers=UI_HEADERS)


class LiveProxy:
    """The control proxy of the new UI in miniature (control/proxy.py): `/live/api/<path>` and `/live/ws/<kind>` reach this mock's own
    live routes when the control session is valid, the path is allowlisted (proxy.allowed_path) and the mock says the live service runs;
    otherwise 401 / 404 / 503 {"state"} (a socket: closed 4401 / 4404 / 4502 after the accept, as the proxy does). POST and DELETE need
    the CSRF token. A pure ASGI wrapper, so WebSockets are rewritten too."""

    def __init__(self, app, ctl: Control, key: str | None = None) -> None:
        self.app, self.ctl, self.key = app, ctl, key

    def _verdict(self, scope) -> tuple[int, str | None]:
        """(0, upstream path) to forward, else (status, None)."""
        path = scope["path"]
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        cookies = dict(c.strip().split("=", 1) for c in headers.get("cookie", "").split(";") if "=" in c)
        sid = cookies.get("lvs")
        if sid not in self.ctl.sessions and not self.ctl.open:
            return 401, None
        csrf = self.ctl.sessions.get(sid if sid in self.ctl.sessions else "open", "")
        if scope["type"] == "http":
            up = PX.allowed_path(path[len("/live/api/"):]) if path.startswith("/live/api/") else None
            if up is None:
                return 404, None
            if scope.get("method", "GET") in ("POST", "DELETE") and headers.get("x-lv-csrf") != csrf:
                return 403, None
            return (0, up) if self.ctl.running() else (503, None)
        kind = path[len("/live/ws/"):]
        if kind not in PX.WS_KINDS:
            return 4404, None
        return (0, f"/ws/{kind}") if self.ctl.running() else (4502, None)

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] not in ("http", "websocket") or not path.startswith(("/live/api/", "/live/ws/")):
            return await self.app(scope, receive, send)
        code, up = self._verdict(scope)
        if code == 0:
            headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() not in (b"cookie", b"origin", b"x-lv-key")]
            if self.key:      # the server-side key, as the proxy adds it
                headers.append((b"x-lv-key", self.key.encode()))
            return await self.app({**scope, "path": up, "raw_path": up.encode(), "headers": headers}, receive, send)
        state = "stopped" if self.ctl.sim in (None, "off", "asleep", "budget", "setup") else self.ctl.sim
        if scope["type"] == "websocket":
            await receive()      # websocket.connect
            await send({"type": "websocket.accept"})
            await send({"type": "websocket.close", "code": {401: 4401}.get(code, code), "reason": state if code == 4502 else ""})
            return
        body = json.dumps({"state": state} if code == 503 else {"detail": {401: "sign in", 403: "bad CSRF token"}.get(code, "not found")}).encode()
        await send({"type": "http.response.start", "status": code, "headers": [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": body})


def add_control_routes(app: FastAPI, ctl: Control) -> None:
    """T226: the control API (mock) and the app files under /app/, with the headers of the design document."""
    def sess(request: Request, post: bool = False) -> str:
        sid = ctl.check(request, post)
        return ctl.sessions[sid]

    @app.get("/app", include_in_schema=False)
    def app_redirect() -> RedirectResponse:
        return RedirectResponse("/app/", status_code=307)

    @app.get("/app/", include_in_schema=False)
    @app.get("/app/{name:path}", include_in_schema=False)
    def app_file(name: str = "") -> Response:
        rel = pathlib.PurePosixPath(name or "app.html")
        path = (APP_STATIC / rel).resolve()
        if APP_STATIC.resolve() not in path.parents or not path.is_file() or path.suffix not in APP_TYPES:
            raise HTTPException(404, "not found")
        return FileResponse(path, media_type=APP_TYPES[path.suffix], headers=APP_HEADERS)

    @app.get("/api/c/status")
    def c_status(request: Request) -> dict:
        csrf = sess(request)
        with ctl.lock:
            return ctl.status(csrf)

    @app.get("/api/c/me")
    def c_me(request: Request) -> dict:      # T232: the session's CSRF token, as lv-control's /api/c/me
        return {"csrf": sess(request)}

    @app.post("/api/c/login")
    async def c_login(request: Request) -> Response:
        try:
            body = await request.json()
            code, out, sid = ctl.login(str(body.get("key", "")))
        except (ValueError, AttributeError):
            code, out, sid = 400, {"detail": "bad request"}, None
        resp = Response(json.dumps(out), status_code=code, media_type="application/json", headers=APP_HEADERS)
        if sid:
            resp.set_cookie("lvs", sid, httponly=True, samesite="strict", max_age=30 * 86400, path="/")
        return resp

    @app.post("/api/c/logout")
    def c_logout(request: Request) -> Response:
        sess(request, True)
        ctl.sessions.pop(request.cookies.get("lvs", ""), None)
        resp = Response(json.dumps({"ok": True}), media_type="application/json")
        resp.delete_cookie("lvs", path="/")
        return resp

    @app.post("/api/c/logout_all")
    def c_logout_all(request: Request) -> dict:
        sess(request, True)
        ctl.sessions.clear()
        ctl.log("logout_all")
        return {"ok": True}

    @app.post("/api/c/account")
    async def c_account(request: Request) -> dict:
        sess(request, True)
        body = await request.json()
        tid, sec = str(body.get("token_id", "")), str(body.get("token_secret", ""))
        if not (tid.startswith("ak-") and sec.startswith("as-") and len(tid) > 6 and len(sec) > 6):
            ctl.log("account", "rejected")
            raise HTTPException(400, "Modal did not accept that token. Check both parts and try again.")
        ctl.account = {"workspace": "mock-workspace", "hint": tid[-4:]}
        ctl.setup_t0, ctl.setup_done = None, False
        ctl.log("account", "verified")
        return {"workspace": "mock-workspace", "token_hint": tid[-4:]}

    @app.post("/api/c/hf")
    async def c_hf(request: Request) -> dict:
        sess(request, True)
        tok = str((await request.json()).get("token", ""))
        if not (tok.startswith("hf_") and len(tok) > 6):
            ctl.log("hf", "rejected")
            raise HTTPException(400, "Hugging Face did not accept that token, or it cannot write.")
        ctl.hf_ok = True
        ctl.log("hf", "verified")
        return {"ok": True}

    @app.post("/api/c/setup")
    def c_setup(request: Request) -> dict:
        sess(request, True)
        if not ctl.account:
            raise HTTPException(409, "Connect your Modal account first.")
        with ctl.lock:
            if ctl.setup_t0 is None or ctl.setup_done:
                ctl.setup_t0, ctl.setup_done = ctl.clock(), False
                ctl.begin([{"type": "step", "id": SETUP_STEPS[0][0], "state": "running"}, {"type": "line", "text": "Setup started"}])
                ctl.log("setup", "started")
        return {"ok": True}

    @app.post("/api/c/start")
    async def c_start(request: Request) -> dict:
        sess(request, True)
        body = await request.json()
        if not ctl.setup_done:
            raise HTTPException(409, "Run Setup first.")
        with ctl.lock:
            ctl.sim, ctl.stop_reason = None, None      # a simulated state ends: the timers run from here
            if ctl.live_t0 is None:
                ctl.minutes = max(1, min(int(body.get("minutes", 60)), 240))
                ctl.live_t0 = ctl.clock()
                ctl.min_containers = 1
                ctl.begin([{"type": "step", "id": "deploy", "state": "done"}, {"type": "step", "id": "containers", "state": "running"},
                           {"type": "line", "text": f"Starting; it stops by itself after {ctl.minutes} minutes"}])
                ctl.log("start", f"{ctl.minutes} min")
        return {"ok": True}

    @app.post("/api/c/stop")
    def c_stop(request: Request) -> dict:
        sess(request, True)
        with ctl.lock:
            ctl.stop()
            if ctl.sim:
                ctl.sim = "off"
        return {"ok": True}

    @app.post("/api/c/extend")
    async def c_extend(request: Request) -> dict:      # Add 30 minutes
        sess(request, True)
        minutes = int((await request.json()).get("minutes", 30))
        with ctl.lock:
            if ctl.live_t0 is None and ctl.sim not in ("watching", "ending"):
                raise HTTPException(409, "The live system is not running.")
            ctl.minutes += max(1, min(minutes, 240))
            if ctl.sim == "ending":
                ctl.sim = "watching"
            ctl.log("extend", f"{minutes} min")
        return {"ok": True, "minutes": ctl.minutes}

    channel_creds: dict = {}      # 4 Dec 2026: "Connect your apps" (the real one: control.jobs Manager.set_notify_channels)

    def channels_view() -> dict:
        from secondlook.watch import notify as NT
        return {"configured": NT.configured(channel_creds), "filled": sorted(channel_creds)}

    @app.get("/api/c/notify/channels")
    def c_channels(request: Request) -> dict:
        sess(request)
        return channels_view()

    @app.post("/api/c/notify/channels")
    async def c_channels_set(request: Request) -> dict:
        sess(request, True)
        from secondlook.watch import notify as NT
        for k, v in ((await request.json()).get("values") or {}).items():
            if k not in NT.ENV_KEYS:
                raise HTTPException(400, f"unknown setting: {k}")
            if (v or "").strip():
                channel_creds[k] = v.strip()
            else:
                channel_creds.pop(k, None)
        return {**channels_view(), "live": None}

    @app.post("/api/c/budget")
    async def c_budget(request: Request) -> dict:
        sess(request, True)
        usd = (await request.json()).get("usd")
        if not isinstance(usd, (int, float)) or not 0 < usd <= 10000:
            raise HTTPException(400, "usd must be a positive number")
        ctl.budget = float(usd)
        if ctl.sim == "budget":
            ctl.sim = "off"
        ctl.log("budget", f"{usd}")
        return {"ok": True, "budget": ctl.budget}

    @app.post("/api/c/idle")
    async def c_idle(request: Request) -> dict:
        sess(request, True)
        minutes = (await request.json()).get("minutes")
        if not isinstance(minutes, int) or not 0 <= minutes <= 720:
            raise HTTPException(400, "minutes must be 0..720")
        ctl.idle_min = minutes
        ctl.log("idle", f"{minutes}")
        return {"minutes": minutes}

    @app.post("/api/c/pair")
    def c_pair(request: Request) -> dict:      # a one-time code that signs another device in (2 minutes)
        sess(request, True)
        code = "".join(secrets.choice("ABCDEFGHJKMNPQRSTUVWXYZ23456789") for _ in range(8))
        ctl.pair_codes[code] = ctl.clock() + 120
        return {"code": code, "expires": ctl.pair_codes[code], "expires_in": 120, "path": f"/app/#pair={code}"}

    @app.post("/api/c/pair/claim")
    async def c_pair_claim(request: Request) -> Response:
        code = str((await request.json()).get("code", "")).strip().upper()
        if ctl.pair_codes.pop(code, 0) < ctl.clock():
            return Response(json.dumps({"detail": "unknown or expired code"}), status_code=400, media_type="application/json")
        sid, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        ctl.sessions[sid] = csrf
        resp = Response(json.dumps({"csrf": csrf}), media_type="application/json", headers=APP_HEADERS)
        resp.set_cookie("lvs", sid, httponly=True, samesite="strict", max_age=30 * 86400, path="/")
        return resp

    @app.get("/api/c/audit")
    def c_audit(request: Request) -> dict:
        sess(request)
        return {"entries": list(reversed(ctl.audit))}

    @app.get("/api/c/handoff")
    def c_handoff(request: Request, to: str = "dash") -> Response:
        sess(request)
        if to not in ("cam", "dash") or ctl.state()[0] != "ready":
            raise HTTPException(409, "The live system is not ready.")
        return RedirectResponse("/" + to, status_code=302, headers={"Cache-Control": "no-store"})

    @app.get("/api/c/events")
    async def c_events(request: Request) -> StreamingResponse:
        sess(request)

        async def gen():
            sent, last = ctl.op_from - 1, None      # a new connection starts with the lines of the current operation
            while not await request.is_disconnected():
                with ctl.lock:
                    ctl.tick()
                    new = [e for e in ctl.events if e["seq"] > sent]
                    sent = new[-1]["seq"] if new else sent
                    st = ctl.status("")
                for e in new:
                    yield f"data: {json.dumps(e)}\n\n"
                snap = json.dumps({k: v for k, v in st.items() if k != "csrf"}, sort_keys=True)
                if snap != last:
                    last = snap
                    yield f"data: {json.dumps({'type': 'state', 'status': json.loads(snap)})}\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def overlay_pump(ws: WebSocket, sub: dict, world: World) -> None:
    """T228: while the page's switch is on (`sub["on"]`, set by its {"type":"overlay_sub"} message) it gets the overlay at most 8 times a second and
    one {"type":"decision","row"} message per changed row (all of them when it switched on), as the live server sends them."""
    sent: dict[str, str] = {}
    last_t, last_sent = None, 0.0
    while True:
        await asyncio.sleep(0.125)
        if not sub["on"]:
            sent.clear()
            last_t = None
            continue
        ov = await asyncio.to_thread(world.overlay)
        if ov["t"] != last_t or time.monotonic() - last_sent > 1.0:      # a still clock (a screenshot run) is repeated once a second, so the page does not call it stale
            last_t, last_sent = ov["t"], time.monotonic()
            await ws.send_json(ov)
        rows = await asyncio.to_thread(world.decision_rows)
        for r in rows:
            s = json.dumps(r, sort_keys=True)
            if sent.get(r["key"]) != s:
                sent[r["key"]] = s
                await ws.send_json({"type": "decision", "row": r})
        for k in [k for k in sent if k not in {r["key"] for r in rows}]:
            del sent[k]
            await ws.send_json({"type": "decision", "row": {"key": k, "removed": True}})


def create_app(key: str | None = None, world: World | None = None, control: Control | None = None) -> FastAPI:
    world = world or World()
    app = FastAPI(title="secondlook dashboard mock")
    control = control or Control()
    add_control_routes(app, control)
    add_ui_routes(app, control)
    app.add_middleware(LiveProxy, ctl=control, key=key)      # the new UI's /live/api/* and /live/ws/* (docs/LIVE_CLOUD_DESIGN.md "Live proxy")
    app.state.control = control

    def authorised(headers, query, cookies=None) -> bool:
        return key is None or headers.get("x-lv-key") == key or query.get("k") == key or (cookies or {}).get(KEY_COOKIE) == key

    @app.middleware("http")
    async def check_key(request: Request, call_next):
        path = request.url.path
        page = path in ("/", "/dash", "/dash.html", "/cam")
        if path.startswith("/api/c/"):      # T226: the control API has its own session (cookie and CSRF), not the live key
            return await call_next(request)
        if (page or path.startswith("/api")) and not authorised(request.headers, request.query_params, request.cookies):
            if page:      # T206: a person who opened the page reads a sentence
                return HTMLResponse(KEY_PAGE, status_code=401, headers={"Cache-Control": "no-store"})
            return Response("access key missing or wrong", status_code=401)
        resp = await call_next(request)
        if key and request.query_params.get("k") == key and request.cookies.get(KEY_COOKIE) != key:      # T206: reopening without ?k= works
            resp.set_cookie(KEY_COOKIE, key, httponly=True, samesite="lax")
        return resp

    @app.get("/cam", include_in_schema=False)
    def cam_page() -> FileResponse:      # T206: the phone page, so it can be audited without the live server
        return FileResponse(STATIC / "cam.html", media_type="text/html", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/cam")
    async def ws_cam(ws: WebSocket) -> None:
        """T206: the phone socket of the live server in miniature: pong for ping, a status every second, the alerts."""
        await ws.accept()
        if not authorised(ws.headers, ws.query_params, ws.cookies):
            await ws.close(code=4401)
            return
        seq, _ = world.events_since(0)

        async def push() -> None:
            nonlocal seq
            while True:
                seq, new = world.events_since(seq)
                for e in new:
                    if e.get("type") in ("alert", "instruction", "plan_error", "alert_ack"):      # T213: the phone also gets the instruction confirmations
                        await ws.send_json(e)
                    elif e.get("type") == "memory_answer":      # T244 (C-33): the camera page gets the answer, flagged for the page that asked
                        await ws.send_json({**e, "asker": world.asker_socket == "cam"})
                await ws.send_json({"type": "status", "rules": len(world.state().get("rules", [])), "people": 0,
                                    "fps_in": world.cam_fps() or 6.0, "stt": True})
                await asyncio.sleep(1.0)

        pusher = asyncio.create_task(push())
        sub = {"on": False}
        overlay_task = asyncio.create_task(overlay_pump(ws, sub, world))
        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    return
                if m.get("bytes") is not None:
                    try:
                        hdr, audio = speech.parse_speech_message(m["bytes"])
                    except speech.SpeechError:
                        world.cam_frames += 1      # a camera frame: 4-byte header length, JSON, JPEG
                        try:      # T232: forwarded to the viewers as the live server does (the scene's clock is the frame time)
                            fh, fj = LIVE.parse_frame_message(m["bytes"])
                            world.cam_last = time.monotonic()
                            world.cam_times.append(world.cam_last)
                            relay.publish(fh, fj, world.now())
                        except LIVE.BadMessage:
                            pass
                        continue
                    world.add_speech("cam", hdr, audio)
                    await ws.send_json({"type": "transcript", "seq": hdr["seq"], "text": world.transcript, "kind": transcript_kind(world.transcript), "stt_s": 0.05})
                elif m.get("text"):
                    j = json.loads(m["text"])
                    if j.get("type") == "ping":
                        await ws.send_json({"type": "pong", "t_ms": j.get("t_ms")})
                    elif j.get("type") == "hello":
                        world.cam_hello = j
                    elif j.get("type") == "paused":      # T213 (A18): the phone page is hidden or visible again
                        world.set_paused(bool(j.get("paused")))
                    elif j.get("type") == "overlay_sub":      # T228: "Show how it works" on or off
                        sub["on"] = bool(j.get("on"))
                    elif j.get("type") == "lens":      # T244 (C-22): the page changed its lens
                        world.lens_changes += 1
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            pusher.cancel()
            overlay_task.cancel()

    relay = app.state.video = LIVE.VideoRelay()      # T232: the pushed live picture
    feeder: dict = {"task": None}

    async def feed_scene() -> None:
        """T232: while no camera page sends frames, the viewers get the rendered scene at 15 fps (the mock's picture without a camera)."""
        n = 0
        while relay.viewers:
            if time.monotonic() - world.cam_last > 1.0:
                j, t = await asyncio.to_thread(world.frame)
                relay.publish({"seq": n, "w": W, "h": H, "t_capture_ms": 0.0}, j, t)
                n += 1
            await asyncio.sleep(1 / 15)

    cam_relays: dict[int, LIVE.VideoRelay] = {}      # /ws/video?cam=<slot> (slot > 0): a relay and a feeder per camera
    cam_feeders: dict[int, asyncio.Task] = {}

    async def feed_cam(cam: int) -> None:
        rl, n = cam_relays[cam], 0
        while rl.viewers:
            j, t = await asyncio.to_thread(world.frame, cam)
            rl.publish({"seq": n, "w": W, "h": H, "t_capture_ms": 0.0, "cam": cam}, j, t)
            n += 1
            await asyncio.sleep(1 / 15)

    @app.websocket(LIVE.VIDEO_PATH)
    async def ws_video(ws: WebSocket) -> None:
        await ws.accept()
        if not authorised(ws.headers, ws.query_params, ws.cookies):
            await ws.close(code=4401)
            return
        cam_q = ws.query_params.get("cam", "0")
        cam = int(cam_q) if cam_q.isdigit() else -1
        if not 0 <= cam < world.n_cams:
            await ws.close(code=4404)
            return
        if cam:
            rl = cam_relays.setdefault(cam, LIVE.VideoRelay())
            task = cam_feeders.get(cam)
            if task is None or task.done():
                cam_feeders[cam] = asyncio.create_task(feed_cam(cam))
            await LIVE.serve_viewer(ws, rl)
            return
        if feeder["task"] is None or feeder["task"].done():
            feeder["task"] = asyncio.create_task(feed_scene())
        await LIVE.serve_viewer(ws, relay)

    @app.get("/", include_in_schema=False)
    @app.get("/dash", include_in_schema=False)
    @app.get("/dash.html", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "dash.html", media_type="text/html", headers={"Cache-Control": "no-store"})

    @app.get("/dash.css", include_in_schema=False)
    def css() -> FileResponse:
        return FileResponse(STATIC / "dash.css", media_type="text/css", headers={"Cache-Control": "no-store"})

    @app.get("/dash.js", include_in_schema=False)
    def js() -> FileResponse:
        return FileResponse(STATIC / "dash.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/speech.js", include_in_schema=False)
    def speech_js() -> Response:      # T191: the voice module the page loads first (the live server serves the same text)
        return Response(speech.CLIENT_JS, media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/static/voice_out.js", include_in_schema=False)
    def voice_out_js() -> FileResponse:      # T208: the spoken-output module both pages load
        return FileResponse(STATIC / "voice_out.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/static/overlay.js", include_in_schema=False)
    def overlay_js() -> FileResponse:      # T228: "Show how it works", loaded by both pages
        return FileResponse(STATIC / "overlay.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/static/capture.js", include_in_schema=False)
    def capture_js() -> FileResponse:      # T244 (C-85): the capture both pages use
        return FileResponse(STATIC / "capture.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/static/overlay.css", include_in_schema=False)
    def overlay_css() -> FileResponse:      # T244 (C-88): the mock had no overlay.css
        return FileResponse(STATIC / "overlay.css", media_type="text/css", headers={"Cache-Control": "no-store"})

    @app.get("/static/tokens.css", include_in_schema=False)
    def tokens_css() -> FileResponse:      # T226: the design tokens both pages load
        return FileResponse(STATIC / "tokens.css", media_type="text/css", headers={"Cache-Control": "no-store"})

    @app.get("/api/tts")
    def api_tts(text: str = "", voice: str = "") -> Response:      # T208: a fake voice: a short tone whose pitch follows the text length
        try:
            tts.clean_voice(voice), tts.clean_text(text)
        except tts.TtsError as e:
            return Response(json.dumps({"detail": str(e)}), status_code=422, media_type="application/json")
        n = int(world.tts_s * tts.RATE)
        tone = 0.3 * np.sin(2 * np.pi * (330 + 4 * len(text)) * np.arange(n) / tts.RATE) * np.hanning(n)
        return Response(tts.wav_bytes(tone), media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/state")
    def state(cam: int = 0) -> dict:
        s = world.state(world.check_cam(cam))
        _, ev = world.events_since(0)
        return {**s, "events": ev[-60:]}

    @app.get("/api/frame.jpg")
    def frame(after: str = "", cam: int = 0) -> Response:
        j, t = world.frame(world.check_cam(cam))
        try:
            if after and t <= float(after) + 1e-6:      # T213 (L2): ?after=<X-Frame-T>: nothing newer than the frame the page has
                return Response(status_code=204, headers={"Cache-Control": "no-store", "X-Frame-T": f"{t:.3f}"})
        except ValueError:
            pass
        return Response(j, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Frame-T": f"{t:.3f}"})

    @app.post("/api/focus/select")
    def select(body: Select) -> dict:
        return world.select(body)

    @app.post("/api/focus/remove")
    def remove(body: Remove) -> dict:
        return world.remove(body.label)

    @app.post("/api/rules/remove")
    def rules_remove(body: Remove, cam: int = 0) -> dict:
        return world.remove_rule(body.label, world.check_cam(cam))

    @app.post("/api/rules/tier")
    def rules_tier(body: TierBody, cam: int = 0) -> dict:
        return world.set_tier(body.label, body.tier, world.check_cam(cam))

    @app.post("/api/rules/level")
    def rules_level(body: web.LevelBody, cam: int = 0) -> dict:
        return world.set_level(body.label, body.level, world.check_cam(cam))

    @app.post("/api/rules/pause")
    def rules_pause(body: web.PauseBody, cam: int = 0) -> dict:
        if (body.minutes is None) == (body.until is None):
            raise HTTPException(400, 'give minutes (0 resumes) or until: "tomorrow"')
        until = web.pause_until(time.time(), body.minutes, body.until, body.tz_offset_min or 0)
        return world.set_pause(body.label, until, world.check_cam(cam))

    @app.get("/api/cameras")
    def cameras_list() -> dict:
        """The camera slots (the multi-camera registry's GET /api/cameras): [{slot, name, device, connected, paused,
        last_frame_age_s, n_rules}] and the most there can be."""
        world.tick()
        with world.lock:
            return {"cameras": world.slots(), "max": 4}

    @app.post("/api/cameras/pause")
    def cameras_pause(body: dict) -> dict:
        """{cam, minutes}: every rule of the slot snoozed (0 resumes), as the live server's POST /api/cameras/pause."""
        cam, minutes = body.get("cam", 0), body.get("minutes")
        if isinstance(cam, bool) or not str(cam).isdigit() or not 0 <= int(cam) < world.n_cams:
            raise HTTPException(404, "no such camera")
        if isinstance(minutes, bool) or not isinstance(minutes, int) or not 0 <= minutes <= 1440:
            raise HTTPException(400, "minutes must be an integer in 0..1440")
        cam = int(cam)
        until = web.pause_until(time.time(), minutes)
        labels = [r["label"] for r in list(world.rules_of(cam))]
        for label in labels:
            world.set_pause(label, until, cam)
        with world.lock:
            paused = world.watch_paused
            if until:
                paused[cam] = until
            else:
                paused.pop(cam, None)
        return {"cam": cam, "paused_until": until or None, "labels": labels}

    @app.post("/api/cameras/name")
    def cameras_name(body: dict) -> dict:
        cam = body.get("cam", 0)
        if isinstance(cam, bool) or not str(cam).isdigit() or not 0 <= int(cam) < world.n_cams:
            raise HTTPException(404, "no such camera")
        try:
            name = CN.clean_name(body.get("name"))
        except CN.CameraNameError as e:
            raise HTTPException(400, str(e)) from e
        with world.lock:
            if name:
                world.cam_names[str(int(cam))] = name
            else:
                world.cam_names.pop(str(int(cam)), None)
        world.emit({"type": "camera_named", "t": round(world.now(), 2), "cam": str(int(cam)), "name": name})
        return {"cam": int(cam), "name": name}

    @app.get("/api/recipes")
    def recipes_list() -> dict:
        return {"recipes": RECIPES.catalog()}

    @app.post("/api/recipes/apply")
    def recipes_apply(body: RecipeApply) -> dict:
        rec = RECIPES.recipe(body.id)
        if rec is None:
            raise HTTPException(404, f"no recipe {body.id!r}")
        idx = list(range(len(rec.rules))) if body.rules is None else body.rules
        if not idx or any(not 0 <= i < len(rec.rules) for i in idx) or len(set(idx)) != len(idx):
            raise HTTPException(400, f"rules must be distinct indexes 0..{len(rec.rules) - 1}")
        for i in idx:
            world.instruct(rec.rules[i].instruction)
        return {"queued": len(idx)}

    @app.get("/api/calibration")
    def calibration() -> dict:
        return {"mode": "shadow", "rules": {}}

    @app.post("/api/memory/answer")
    def memory_answer(body: Answer) -> dict:
        return world.answer(body.yes)

    @app.post("/api/instruct")
    def instruct(body: Instruct, cam: int = 0) -> dict:
        return world.instruct(body.text, world.check_cam(cam))

    @app.post("/api/instruct/preview")
    def instruct_preview(body: Instruct, cam: int = 0) -> dict:      # the live loop's preview: the reading, nothing applied
        if len(body.text.strip()) > web.MAX_INSTRUCTION_CHARS:
            raise HTTPException(400, f"Instruction too long ({web.MAX_INSTRUCTION_CHARS} characters)")
        return world.preview(body.text, world.check_cam(cam))

    @app.post("/api/alerts/{aid}/ack")
    async def alert_ack(aid: str, request: Request) -> dict:      # T244 (C-84): OK on one device is seen by every device
        find_alert(aid)
        raw = await request.body()
        try:      # the live server's optional {"by": "<display name>"}
            by = LIVE.ack_name((json.loads(raw) if raw.strip() else {}).get("by"))
        except (ValueError, AttributeError) as e:
            raise HTTPException(400, str(e) if isinstance(e, LIVE.AckNameError) else "bad JSON") from e
        world.emit({"type": "alert_ack", "id": aid, "t": round(world.now(), 2), **({"by": by} if by else {}), "wall": round(time.time(), 3)})
        return {"acked": aid, **({"by": by} if by else {})}

    web.add_person_memory_routes(app, world.memory, world.asker)      # T199: the routes of the live server, on the mock's memory

    @app.get("/api/history/sessions")
    def sessions() -> dict:
        world.tick()
        with world.lock:
            return {"sessions": [world.session_row(s) for s in reversed(world.sessions)]}

    def find_session(sid: str) -> dict:
        s = next((x for x in world.sessions if x["id"] == sid), None)
        if s is None:
            raise HTTPException(404, "no such session")
        return s

    @app.get("/api/history/sessions/{sid}")
    def session(sid: str) -> dict:
        world.tick()
        with world.lock:
            s = find_session(sid)
            return {**world.session_row(s), "rules": s["rules"], "stats": s["stats"],
                    "alerts": [world.public(a) for a in reversed(s["alerts"])]}

    def find_alert(aid: str) -> dict:
        world.tick()
        a = world.alerts.get(aid)
        if a is None:
            raise HTTPException(404, "no such alert")
        return a

    @app.get("/api/history/alerts/{aid}")
    def alert(aid: str) -> dict:
        a = find_alert(aid)
        return {**world.public(a), "detail": a.get("detail"), "frames": [f"/api/history/alerts/{aid}/frame/{k}.jpg" for k in range(8)]}

    @app.post("/api/alerts/{aid}/feedback")
    def alert_feedback(aid: str, body: web.Feedback) -> dict:      # a rating, seen by every device (alert_feedback)
        a = find_alert(aid)
        note = (body.note or "").strip() or None
        a["rating"] = {"verdict": body.verdict, "note": note}
        world.emit({"type": "alert_feedback", "id": aid, "verdict": body.verdict, "rule_id": a.get("rule_id"), "label": a["rule"],
                    "note": note})
        return {"id": aid, "verdict": body.verdict, "note": note, "rule_id": a.get("rule_id"), "label": a["rule"], "wall": time.time()}

    clip_views: list[dict] = []      # the mock's clip-view log (the live store keeps it in history.sqlite)

    @app.get("/api/history/alerts/{aid}/clip.webp")
    def alert_clip(aid: str, by: str | None = None) -> Response:
        a = find_alert(aid)
        frames = [jpeg(render(a["scene_t"] - 1.4 + 0.2 * k)) for k in range(8)]
        clip_views.insert(0, {"aid": aid, "wall": time.time(), "viewer": (by or None) and by[:32], "kind": "clip", "rule": a["rule"],
                              "session": None})
        del clip_views[500:]
        return Response(web.animated_webp(frames), media_type="image/webp", headers={"Cache-Control": "private, no-cache"})

    @app.get("/api/history/clip_views")
    def get_clip_views(limit: int = 100) -> dict:
        return {"views": clip_views[: max(1, min(limit, 500))]}

    @app.get("/api/history/alerts/{aid}/thumb.jpg")
    def thumb(aid: str) -> Response:
        a = find_alert(aid)
        return Response(jpeg(render(a["scene_t"], 320, 180), 75), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/history/alerts/{aid}/frame/{k}.jpg")
    def alert_frame(aid: str, k: int) -> Response:
        a = find_alert(aid)
        if not 0 <= k < 8:
            raise HTTPException(404, "frame index 0..7")
        return Response(jpeg(render(a["scene_t"] - 1.4 + 0.2 * k)), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/history/summary")
    def summary(days: int = 7) -> dict:
        return world.summary(max(1, min(days, 90)))

    retention = {"keep_days": 30}      # the mock's history retention (the live store keeps it under its root)

    @app.get("/api/history/retention")
    def get_retention() -> dict:
        return dict(retention)

    @app.post("/api/history/retention")
    def set_retention(body: web.Retention) -> dict:
        lowered = body.keep_days < retention["keep_days"]
        retention["keep_days"] = body.keep_days
        return {"keep_days": body.keep_days, "purging": lowered}

    def alerts_between(lo_ms: int, hi_ms: int) -> list[dict]:
        world.tick()
        with world.lock:
            al = list(world.alerts.values())
        out = []
        for a in al:
            w = dt.datetime.fromisoformat(a["wall"]).timestamp()
            if lo_ms <= w * 1000 < hi_ms:
                out.append({"id": a["id"], "wall": w, "rule": a["rule"], "person": a["person"], "p": a["p"]})
        return sorted(out, key=lambda a: a["wall"])

    # the digest route of the live server (web.add_digest_routes) on the mock's alerts and memory; its summary is the mock model's
    web.add_digest_routes(app, types.SimpleNamespace(alerts_between=alerts_between, memory=world.memory),
                          lambda system, prompt, schema, step: json.dumps(
                              {"summary": " ".join(ln[2:] for ln in prompt.splitlines() if ln.startswith("- "))}))

    # item 9: the live server's zone routes on a zone store in RAM
    zone_store = ZN.ZoneStore(None)

    @app.get("/api/zones")
    def zones_get() -> dict:
        return {"camera": LIVE.ZONE_CAM, "zones": [dataclasses.asdict(z) for z in zone_store.get(LIVE.ZONE_CAM)]}

    @app.post("/api/zones")
    def zones_set(body: dict) -> dict:
        zs = body.get("zones")
        if not isinstance(zs, list) or not all(isinstance(z, dict) for z in zs):
            raise HTTPException(400, "zones must be a list of objects")
        try:
            made = zone_store.set(LIVE.ZONE_CAM, zs)
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from e
        out = [dataclasses.asdict(z) for z in made]
        world.emit({"type": "zones_changed", "t": round(world.now(), 2), "zones": out})
        return {"camera": LIVE.ZONE_CAM, "zones": out}

    # item 10: routine checks (counted from the mock's memory rows) and the 24 h timeline of the mock's alerts
    routine_store = RT.RoutineStore(None)

    @app.get("/api/routines")
    def routines_get() -> dict:
        now = time.time()
        return {"routines": [{**routine_store.to_dict(r), "count": 0, "state": RT.evaluate(r, 0, now)} for r in routine_store.list()]}

    @app.post("/api/routines")
    def routines_post(body: dict) -> dict:
        tz = body.get("tz_offset_min", 0)
        r = RT.parse_routine(str(body.get("text") or ""), tz if isinstance(tz, int) else 0)
        if r is None:
            raise HTTPException(400, "say it like: remind me if P1 has not taken medicine by 9 PM")
        routine_store.add(r)
        world.emit({"type": "routine_added", "t": round(world.now(), 2), "routine": routine_store.to_dict(r)})
        return {"routine": routine_store.to_dict(r)}

    @app.delete("/api/routines")
    def routines_delete(id: str = "") -> dict:
        if not routine_store.delete(id):
            raise HTTPException(404, "no such routine")
        return {"deleted": id}

    def timeline(lo_ms: int, hi_ms: int) -> dict:
        als = [{"id": a["id"], "t_ms": int(a["wall"] * 1000), "rule": a["rule"], "person": a["person"],
                "verdict": (find_alert(a["id"]).get("rating") or {}).get("verdict")} for a in alerts_between(lo_ms, hi_ms)]
        return {"from_ms": lo_ms, "to_ms": hi_ms, "lanes": HIST.timeline_lanes(als, 6000)}

    web.add_timeline_route(app, timeline)

    # item 11: opt-in names of the mock's people (no face memory here: a name is kept per label)
    names = world.names

    @app.post("/api/faces/alias")
    def faces_alias(body: dict) -> dict:
        ref, name = body.get("ref"), " ".join(str(body.get("name") or "").split()) or None
        if not isinstance(ref, str) or not re.fullmatch(r"P\d{1,4}", ref):
            raise HTTPException(404, "no such person in the face memory")
        if name is not None and (not FACE.ALIAS_RE.match(name) or any(n.lower() == name.lower() and lb != ref for lb, n in names.items())):
            raise HTTPException(400, "a name is 1-32 letters, spaces, apostrophes, dots or hyphens, given to one person")
        try:      # a name needs a consent record, kept with it (face.check_consent)
            consent = FACE.check_consent(body.get("consent")) if name is not None else None
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        old = names.pop(ref, None)
        world.consents.pop(old or "", None)
        if name is not None:
            names[ref] = name
            world.consents[name] = consent
        world.emit({"type": "faces_alias", "t": round(world.now(), 2), "pid": ref, "alias": name})
        return {"pid": ref, "alias": name, "consent": consent}

    @app.post("/api/faces/forget_name")
    def faces_forget_name(body: dict) -> dict:
        name = " ".join(str(body.get("name") or "").split()).lower()
        lb = next((k for k, n in names.items() if n.lower() == name), None)
        if lb is None:
            raise HTTPException(404, "nobody has that name")
        n = names.pop(lb)
        world.consents.pop(n, None)
        return {"forgotten": n, "sessions": 1, "rows": sum(world.memory.forget_person(f"{lb}@{x['id']}") for x in list(world.sessions))}

    app.state.names = names

    # the notification settings of the live server (notify.py view: settings, configured channels, public base) and its test
    notify = {"settings": {"level1": ["ntfy"], "level2": ["ntfy", "email"], "escalate_after_s": 300, "include_image": True, "notify_health": True,
                           "quiet": [], "quiet_tz_offset_min": 0},
              "configured": {"telegram": False, "ntfy": True, "email": True, "sms": False, "webhook": False},
              "channels": ["telegram", "ntfy", "email", "sms", "webhook"], "public_base": True, "pending": 0}

    @app.get("/api/notify/settings")
    def notify_get() -> dict:
        return notify

    @app.post("/api/notify/settings")
    def notify_set(body: dict) -> dict:
        for k in ("level1", "level2"):
            if k in body:
                if not isinstance(body[k], list) or any(c not in notify["channels"] for c in body[k]):
                    raise HTTPException(400, f"{k} must list known channels")
                notify["settings"][k] = body[k]
        for k in ("escalate_after_s", "include_image", "notify_health"):
            if k in body:
                notify["settings"][k] = body[k]
        quiet = {k: body[k] for k in ("quiet", "quiet_tz_offset_min") if k in body}
        if quiet:      # quiet hours, validated as the live notifier does
            try:
                got = NT.validate_settings(quiet)
            except NT.SettingsError as e:
                raise HTTPException(400, str(e)) from e
            notify["settings"].update({k: got[k] for k in quiet})
        return notify

    @app.post("/api/notify/test")
    def notify_test() -> dict:
        return {"results": {ch: {"ok": True, "error": None} for ch in notify["settings"]["level1"] if notify["configured"].get(ch)}}

    @app.post("/api/health/settings")
    def health_settings(body: dict) -> dict:      # item 5: {"dark_ok": bool}
        if not isinstance(body.get("dark_ok"), bool):
            raise HTTPException(400, "dark_ok must be true or false")
        world.dark_ok = body["dark_ok"]
        return {"state": "ok", "since_s": 0.0, "dark_ok": world.dark_ok, "detail": ""}

    @app.post("/api/faces/retention")
    def faces_retention(body: dict) -> dict:
        mode = body.get("mode")
        if mode not in ("hours", "days", "week", "always"):
            raise HTTPException(400, "mode must be hours, days, week or always")
        return {"retention": {"hours": f"{body.get('value') or 6}h", "days": f"{body.get('value') or 2}d"}.get(mode, mode), "people": len(names)}

    @app.get("/api/faces/export")
    def faces_export() -> Response:
        out = {"retention": "week", "encrypted": False, "n_people": len(names), "n_samples": 0, "people": [], "names": dict(names)}
        return Response(json.dumps(out), media_type="application/json", headers={"Content-Disposition": 'attachment; filename="face-memory-export.json"'})

    @app.post("/api/faces/forget_all")
    def faces_forget_all() -> dict:
        n = len(names)
        names.clear()
        world.consents.clear()
        return {"forgotten": n}

    @app.post("/api/memory/forget")
    def memory_forget(body: dict) -> dict:      # the live server's route: {"session": id} or {"all": true}
        session, everything = body.get("session"), body.get("all") is True
        if everything == (session is not None) or (session is not None and not isinstance(session, str)):
            raise HTTPException(400, "give a session id or all: true")
        rows = world.memory.forget(None if everything else session)
        app.state.digest_cache.clear()
        return {"forgotten": {"rows": rows, "keyframes": 0}, "all": everything}

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket) -> None:
        await ws.accept()      # T244 (C-88): accepted, then closed with 4401, as the live server does (it was refused before the accept)
        world.events_sockets += 1
        if not authorised(ws.headers, ws.query_params) or world.session_lost:      # the cookie is not read here: tests/unit/test_dash_mock.py keeps one client
            await ws.close(code=4401)
            return
        seq, _ = world.events_since(0)
        last_state, last_tracks_t = 0.0, None
        sub = {"on": False}      # T228: the page's "Show how it works" switch
        replies: asyncio.Queue = asyncio.Queue()

        async def listen() -> None:
            """T192: a push-to-talk recording is answered with MOCK_TRANSCRIPT (no recognition), a bad one with its error."""
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    return
                if m.get("text") is not None:      # T207: use_camera and camera_cmd, answered like the live server
                    try:
                        j = json.loads(m["text"])
                    except ValueError:
                        j = None
                    if isinstance(j, dict) and j.get("type") == "use_camera" and world.use_camera(j.get("id")):
                        replies.put_nowait({"type": "cameras", "cameras": world.cameras()})
                    elif isinstance(j, dict) and j.get("type") == "overlay_sub":      # T228
                        sub["on"] = bool(j.get("on"))
                    elif (isinstance(j, dict) and j.get("type") == "camera_cmd" and j.get("cmd") in ("next_lens", "start", "stop")
                          and j.get("id") in {c["id"] for c in world.cams}):
                        world.cam_cmds.append(j)
                    else:
                        replies.put_nowait({"type": "error", "reason": "unknown camera"})
                    continue
                if m.get("bytes") is None:
                    continue
                try:
                    hdr, audio = speech.parse_speech_message(m["bytes"])
                except speech.SpeechError as e:
                    replies.put_nowait({"type": "transcript", "seq": None, "error": str(e)})
                    continue
                world.add_speech("events", hdr, audio)
                replies.put_nowait({"type": "transcript", "seq": hdr["seq"], "text": world.transcript, "kind": transcript_kind(world.transcript), "stt_s": 0.05,
                                    "audio_s": round(hdr["dur_ms"] / 1000.0, 2)})

        listener = asyncio.create_task(listen())
        overlay_task = asyncio.create_task(overlay_pump(ws, sub, world))
        try:
            while not listener.done():
                while not replies.empty():
                    await ws.send_json(replies.get_nowait())
                seq, new = world.events_since(seq)
                for e in new:
                    if e.get("type") == "memory_answer":      # T244 (C-33): asker: true for the socket whose recording asked
                        e = {**e, "asker": world.asker_socket == "events"}
                    await ws.send_json({"type": "event", "event": e})
                if time.time() - last_state >= 0.5:
                    last_state = time.time()
                    await ws.send_json({"type": "state", "state": world.state()})
                tr = world.tracks_message()      # T244 (C-76): every tracker result, with its frame time
                if last_state and tr["t"] != last_tracks_t:
                    last_tracks_t = tr["t"]
                    await ws.send_json(tr)
                await asyncio.sleep(1 / 16)
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            listener.cancel()
            overlay_task.cancel()

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--key", default=None, help="require this access key (header X-LV-Key or ?k=)")
    ap.add_argument("--control-key", default="mock-key", help="T226: the key the app's sign-in accepts (the mock of lv-control)")
    ap.add_argument("--step-s", type=float, default=1.2, help="T226: seconds per Setup / warm-up step of the mock control service")
    ap.add_argument("--control-url", default="", help="T244: the app's address the state names (control_url); default: this mock's /app")
    ap.add_argument("--open", action="store_true", help="new UI: no sign-in needed, account connected and Setup done")
    ap.add_argument("--sim", choices=SIM_STATES, default=None,
                    help="new UI: start in this lifecycle state (also /ui/?sim=<state>, or ?sim=real for the timers)")
    ap.add_argument("--cams", type=int, default=1, choices=range(1, 5), metavar="N",
                    help="camera slots 1-4 (GET /api/cameras, ?cam=<slot> on state, frame.jpg, instruct, rules/*, /ws/video)")
    a = ap.parse_args()
    print(f"dashboard mock: http://127.0.0.1:{a.port}/dash" + (f"?k={a.key}" if a.key else ""))
    print(f"app mock: http://127.0.0.1:{a.port}/app/   (sign in with the key {a.control_key!r}; token ak-..., secret as-..., HF hf_...)")
    print(f"new UI: http://127.0.0.1:{a.port}/ui/   (?sim=" + "|".join(SIM_STATES) + "|real)")
    world = World()
    world.control_url = a.control_url or f"http://127.0.0.1:{a.port}"
    world.set_cams(a.cams)
    ctl = Control(a.control_key, a.step_s)
    if a.open:
        ctl.open_up()
    ctl.sim = a.sim
    uvicorn.run(create_app(a.key, world=world, control=ctl), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
