"""T228 ("Show how it works"): what the live view draws on the picture and in its side panel, made from what the pipeline already
has. Nothing here runs a model or changes a decision: it reads the tracker's newest result, the SAM 3 records the focus keeper
received (with the mask outline the SAM step made anyway) and the loop's events, scores and event state.

`OverlayBuilder.build()` -> {"type": "overlay", "t", "w", "h", "tracks": [...], "masks": [...], "untracked": [...]} (< 4 KB):
`t` is the frame time of the tracker result (the `X-Frame-T` of /api/frame.jpg, so a page draws it on the matching frame);
a track is {"id", "label", "box", "selected", "fresh"} (`fresh`: its mask is within MASK_FRESH_MS of this frame); a mask is
{"label", "id", "poly" [[x, y]...] <= 64 points in frame pixels, "age_ms", "score"}.

`DecisionBoard` keeps one row per (rule, person): the latest proposer score, the per-person check score with its cutoff, the
confirm result, the event state and the stage times; `changed()` gives the rows that changed since the last call (one message
each on the wire: {"type": "decision", "row": {...}})."""
from __future__ import annotations

import collections
import copy
import json
import threading

OVERLAY_EVERY_S = 0.0625     # at most 16 overlay messages a second (T238: the tracker's rate, so the boxes follow every frame)
OVERLAY_MAX_BYTES = 4000
TRACKS_MASK_BYTES = 3000     # the outlines in a {"type": "tracks"} message (16 a second to every viewer)
MASK_FRESH_MS = 1500         # a mask this close to the frame is "fresh" (SAM steps every 0.25 s, T238: up to 16/s; the box comes back later)
MASK_PAIR_MS = 3000          # a mask record further than this from the frame is not drawn
MIN_POLY_POINTS = 8
MASK_SHIFT_MAX_S = 0.15      # T238: the tracker result used for a mask's own frame is at most this far from it (2 frames at 16 fps)


def _ms(seconds) -> int | None:
    return None if not isinstance(seconds, int | float) or isinstance(seconds, bool) else round(seconds * 1000)


def _size(msg: dict) -> int:
    return len(json.dumps(msg, separators=(",", ":")))


def fit_overlay(msg: dict, limit: int = OVERLAY_MAX_BYTES) -> dict:
    """Thin the outlines (every second point) until the message is under `limit` bytes; then drop the "not tracked" boxes."""
    while _size(msg) > limit:
        thin = [m for m in msg["masks"] if len(m["poly"]) > MIN_POLY_POINTS]
        if thin:
            for m in thin:
                m["poly"] = m["poly"][::2]
        elif msg["untracked"]:
            msg["untracked"] = []
        else:
            break
    return msg


class OverlayBuilder:
    """Reads, never writes: the tracker result, `labels.annotate` (P1.. names), `focus.active()` (who is selected) and the SAM records.
    T267 (C3, W39-W40): none of these waits for a producer's step: the labels and the focus keeper answer from the snapshot they
    published when a step holds their lock."""

    def __init__(self, loop, labels) -> None:
        self.loop, self.labels = loop, labels
        self.sig = None
        self.n = 0

    def _records(self, people, label: str, published: dict | None = None) -> list[dict]:
        """The SAM records of `label` with an outline: those the focus keeper published at the end of its last step (`published`,
        `SessionPeople.masks()`), and the newer ones the SAM client has received since (its own list, no lock of the focus keeper)."""
        sam = getattr(people, "sam", None)
        if sam is None:
            return []
        if hasattr(sam, "focus_history"):
            recs = sam.focus_history(label)
        else:
            recs = [sam.focus_latest(label)]
        out = [r for r in (published or {}).get(label, ()) if r is not None and r.get("poly")]
        seen = {id(r) for r in out}
        return out + [r for r in recs if r is not None and r.get("poly") and id(r) not in seen]

    @staticmethod
    def shift(tracks, tid, t_mask: float, box_now, box_mask=None) -> tuple[float, float] | None:
        """T238: how far the box of `tid` moved between the mask's frame (`t_mask`, buffer time) and now (`box_now`): (dx, dy) of
        its centre, from `box_mask` (when SAM is primary) else the tracker result nearest the mask's frame (within MASK_SHIFT_MAX_S);
        None when either box is unknown."""
        if box_now is None:
            return None
        if box_mask is not None:
            b0 = box_mask
        else:
            if tracks is None or not hasattr(tracks, "trail_since"):
                return None
            best = None
            for tt, persons in tracks.trail_since(t_mask - MASK_SHIFT_MAX_S):
                if abs(tt - t_mask) > MASK_SHIFT_MAX_S:
                    continue
                b = next((p["box"] for p in persons if p.get("id") == tid), None)
                if b is not None and (best is None or abs(tt - t_mask) < best[0]):
                    best = (abs(tt - t_mask), b)
            if best is None:
                return None
            b0 = best[1]
        return ((box_now[0] + box_now[2] - b0[0] - b0[2]) / 2.0, (box_now[1] + box_now[3] - b0[1] - b0[3]) / 2.0)

    def masks(self, people, t: float, bound: dict[str, int], tracks=None, persons=None) -> list[dict]:
        """Per selected person the SAM record with an outline whose frame is nearest to the tracker time `t`. T238: an older mask is
        moved with the person's box (its "shift" [dx, dy]): SAM steps less often than the tracker, the box moves every frame.
        T340: when SAM is primary, uses SAM's box (`_sam_primary_box` and `best["box"]`) instead of the tracker id's box."""
        out = []
        t0 = people.sam_t0() if people is not None and getattr(people, "sam", None) is not None else 0.0
        now_box = {p["id"]: p["box"] for p in persons or ()}
        published = people.masks() if callable(getattr(people, "masks", None)) else None      # T267 (C3): no focus lock
        sam_primary = bool(getattr(people, "sam_primary", False))
        sam_box_fn = getattr(people, "_sam_primary_box", None) if sam_primary else None
        for label, tid in bound.items():
            best = min(self._records(people, label, published), key=lambda r: abs(t - (r["t"] + t0)), default=None)
            if best is None:
                continue
            age = round((t - (best["t"] + t0)) * 1000)
            if abs(age) > MASK_PAIR_MS:
                continue
            ok_id = tid is not None and tid >= 0
            sam_now = sam_box_fn(label, t) if callable(sam_box_fn) else None
            box_now = sam_now if sam_now is not None else now_box.get(tid)
            box_mask = best.get("box") if sam_now is not None else None
            d = self.shift(tracks, tid, best["t"] + t0, box_now, box_mask=box_mask) if (ok_id or sam_now is not None) and age > 0 else None
            dx, dy = d if d is not None else (0.0, 0.0)
            m = {"label": label, "id": tid if ok_id else None, "age_ms": age, "score": round(float(best["score"]), 3),
                 "poly": [[round(x + dx), round(y + dy)] for x, y in best["poly"]], "_mt": best["t"]}
            if d is not None:
                m["shift"] = [round(dx), round(dy)]
            out.append(m)
        return out

    @staticmethod
    def outlines(people, t: float, bound: dict[str, int]) -> list[dict]:
        """The tracks relay's outlines: per followed person the record nearest the tracker time `t` among those the focus keeper
        published (`people.masks()`, its immutable snapshot), within MASK_PAIR_MS. Read-only and lock-free, unlike `masks`, whose
        SAM-primary path writes the focus keeper's SAM history: this runs 16 times a second on the relay thread, beside the watch loop.
        Any failure gives no outlines (the boxes still go out)."""
        try:
            if people is None or getattr(people, "sam", None) is None or not callable(getattr(people, "masks", None)):
                return []
            published = people.masks()
            t0 = people.sam_t0()
            out = []
            for label, tid in bound.items():
                recs = [r for r in published.get(label, ()) if r is not None and r.get("poly")]
                best = min(recs, key=lambda r: abs(t - (r["t"] + t0)), default=None)
                if best is None:
                    continue
                age = round((t - (best["t"] + t0)) * 1000)
                if abs(age) > MASK_PAIR_MS:
                    continue
                out.append({"label": label, "id": tid if tid is not None and tid >= 0 else None, "age_ms": age,
                            "poly": [[round(x), round(y)] for x, y in best["poly"]]})
            return out
        except Exception:  # noqa: BLE001 - an outline is never worth the relay thread
            return []

    def tracks_message(self, after_t: float | None = None) -> dict | None:
        """T243 (C-76): the boxes, for every viewer, once per tracker result: {"type": "tracks", "t", "w", "h", "persons": [{"id",
        "label", "box", "selected"}], "masks": [{"label", "id", "age_ms", "poly"}]} ("masks": the SAM outline of each followed
        person, only when there is one); `t` is the frame time of the result (the `t` of the video frame header), so the page draws
        the boxes on the frame they belong to. None when there is no tracker, no result, or the newest one has the time `after_t` (already sent)."""
        tracks = getattr(self.loop, "tracks", None)
        if tracks is None:
            return None
        res = self.labels.annotate(tracks.latest())
        t = res.get("t") if res else None
        if t is None or t == after_t:
            return None
        people = getattr(self.loop, "focus", None)
        bound = people.active() if people is not None else {}
        selected = {tid for tid in bound.values() if tid is not None and tid >= 0}
        msg = {"type": "tracks", "t": t, "w": res.get("w"), "h": res.get("h"),
               "persons": [{"id": p["id"], "label": p.get("label"), "box": [round(v) for v in p["box"]], "selected": p["id"] in selected}
                           for p in res.get("persons", [])]}
        # the SAM outline of each followed person (the Live view draws it), thinned to TRACKS_MASK_BYTES
        masks = self.outlines(people, t, bound) if bound else []
        if not masks:
            return msg      # no one followed, or no outline yet: no "masks" key
        msg["masks"] = masks
        while _size({"masks": msg["masks"]}) > TRACKS_MASK_BYTES:
            thin = [m for m in msg["masks"] if len(m["poly"]) > MIN_POLY_POINTS]
            if not thin:
                break
            for m in thin:
                m["poly"] = m["poly"][::2]
        return msg

    def build(self, force: bool = False) -> dict | None:
        """The overlay message for the tracker's newest result; None when nothing changed since the last one (unless `force`) or there is no result."""
        tracks = getattr(self.loop, "tracks", None)
        if tracks is None:
            return None
        res = self.labels.annotate(tracks.latest())
        t = res.get("t") if res else None
        if t is None:
            return None
        people = getattr(self.loop, "focus", None)
        bound = people.active() if people is not None else {}
        masks = self.masks(people, t, bound, tracks, res.get("persons"))
        sig = (t, tuple((m["label"], m["_mt"], m["id"]) for m in masks), tuple(sorted(bound.items())))
        if sig == self.sig and not force:
            return None
        self.sig = sig
        fresh = {m["id"] for m in masks if m["id"] is not None and abs(m["age_ms"]) <= MASK_FRESH_MS}
        selected = {tid for tid in bound.values() if tid is not None and tid >= 0}
        un_t, un = tracks.untracked() if hasattr(tracks, "untracked") else (None, [])
        self.n += 1
        msg = {"type": "overlay", "n": self.n, "t": t, "w": res.get("w"), "h": res.get("h"),
               "tracks": [{"id": p["id"], "label": p.get("label"), "box": [round(v) for v in p["box"]], "selected": p["id"] in selected,
                           "fresh": p["id"] in fresh} for p in res.get("persons", [])],
               "masks": [{k: v for k, v in m.items() if k != "_mt"} for m in masks],
               "untracked": [[round(v) for v in b] for b in un] if un_t == t else []}
        return fit_overlay(msg)


class DecisionBoard:
    """One row per (rule, person), made of the loop's own events (`observe`, any thread) and its state (`refresh`: proposer scores, event state)."""

    def __init__(self, loop) -> None:
        self.loop = loop
        self.rows: dict[str, dict] = {}
        self.sent: dict[str, str] = {}
        self._lock = threading.RLock()
        self._inbox: collections.deque[dict] = collections.deque()      # T267 (C4): events observed, applied in order by `refresh`

    def _row(self, label: str, person: str | None) -> dict:
        key = f"{label}|{person or 'everyone'}"
        r = self.rows.get(key)
        if r is None:
            name = label[:-len(f" ({person})")] if person and label.endswith(f" ({person})") else label      # "drinks (P1)" -> "drinks"
            r = self.rows[key] = {"key": key, "rule": label, "name": name, "person": person, "question": None,
                                  "proposer": {"p": None, "t": None},
                                  "check": {"p": None, "thr": getattr(self.loop, "attrib_thr", None), "t": None},
                                  "confirm": {"result": None, "reason": None, "p_x": None, "p_y": None, "shadow": False},
                                  "state": "idle", "alert_t": None,
                                  "stages": {"proposer_ms": None, "check_ms": None, "confirm_ms": None, "alert_ms": None}}
        return r

    def observe(self, ev: dict) -> None:
        """A loop event (the hub's subscriber thread). T267 (C4, W41): the emitting thread never waits for the board's lock: the event is
        kept and applied now when the lock is free, else by the holder (an overlay build: `refresh`), in order either way."""
        self._inbox.append(ev)
        if self._lock.acquire(blocking=False):
            try:
                self._drain()
            finally:
                self._lock.release()

    def _drain(self) -> None:
        """The kept events, oldest first (the lock held)."""
        while True:
            try:
                ev = self._inbox.popleft()
            except IndexError:
                return
            self._apply(ev)

    def _apply(self, ev: dict) -> None:
        kind = ev.get("type")
        if kind in ("person_check", "vetoed", "shadow_alert", "alert", "event_update", "rule_removed") and not (ev.get("label") or ev.get("rule")):
            return
        with self._lock:
            if kind == "rule_removed":
                for k in [k for k, r in self.rows.items() if r["rule"] == ev.get("label")]:
                    del self.rows[k]
                return
            if kind == "person_check":
                r = self._row(ev.get("rule"), ev.get("person"))
                r["check"].update(p=ev.get("p_yes"), t=ev.get("t_end", ev.get("t")))
                r["stages"]["check_ms"] = _ms(ev.get("attrib_s"))
            elif kind == "vetoed":
                r = self._row(ev.get("label"), ev.get("person"))
                r["confirm"] = {"result": "vetoed", "reason": ev.get("reason"), "p_x": ev.get("p_x"), "p_y": ev.get("p_y"), "shadow": False}
                r["stages"]["confirm_ms"] = _ms(ev.get("delay_s"))
            elif kind == "shadow_alert" and "confirm_ok" in ev:      # the person check decides; the confirm is only logged
                r = self._row(ev.get("label"), ev.get("person"))
                r["confirm"] = {"result": "yes" if ev["confirm_ok"] else "vetoed", "reason": None if ev["confirm_ok"] else "not gating",
                                "p_x": ev.get("p_x"), "p_y": ev.get("p_y"), "shadow": True}
                r["stages"]["confirm_ms"] = _ms(ev.get("delay_s"))
            elif kind == "alert":
                r = self._row(ev.get("label"), ev.get("person"))
                r["state"], r["alert_t"] = "alerted", ev.get("t")
                conf = ev.get("confirm") if isinstance(ev.get("confirm"), dict) else None
                if conf:
                    r["confirm"] = {"result": "yes", "reason": None, "p_x": conf.get("p_x"), "p_y": conf.get("p_y"), "shadow": False}
                    r["stages"]["confirm_ms"] = _ms(conf.get("delay_s"))
                if ev.get("source") == "person_check" and ev.get("attrib_p") is not None:
                    r["check"]["p"], r["check"]["t"] = ev["attrib_p"], ev.get("t")
                    r["stages"]["check_ms"] = _ms(ev.get("attrib_s"))
                te, tw = ev.get("t_emit"), ev.get("t_window_end")
                if isinstance(te, int | float) and isinstance(tw, int | float):
                    r["stages"]["alert_ms"] = _ms(te - tw)
            elif kind == "event_update":
                self._row(ev.get("label"), ev.get("person"))["state"] = "ongoing"

    def refresh(self) -> None:
        """The rules now, the proposer's newest score of each, and the event state (an event ends when its gap has passed)."""
        loop = self.loop
        items = list(getattr(loop, "items", ()))
        with self._lock:
            self._drain()
            labels = {w.label for w in items}
            for k in [k for k, r in self.rows.items() if r["rule"] not in labels]:
                del self.rows[k]
            wins = getattr(loop, "windows", None) or []
            last = wins[-1] if wins else None
            for w in items:
                scope = getattr(w, "scope", None)
                person = None if scope in (None, "everyone") else scope
                r = self._row(w.label, person)
                r["question"] = getattr(w, "question", None)
                r["check"]["thr"] = getattr(loop, "attrib_thr", None)
                h = (getattr(loop, "hist", None) or {}).get(w.label)
                if h:
                    end, y, n = h[-1]
                    r["proposer"] = {"p": round(y / (y + n), 4) if y + n > 0 else None, "t": round(end, 2)}
                    if last is not None and abs(last.get("end", -1) - end) < 1e-6:
                        r["stages"]["proposer_ms"] = _ms(last.get("qwen_s"))
            gap, rel = getattr(loop, "event_gap_s", None), getattr(loop, "_rel", None)
            events = getattr(loop, "_events", None) or {}
            if gap is not None and callable(rel):
                now = rel()
                for r in self.rows.values():
                    ev = events.get(r["rule"])
                    if ev is None or now - ev["t_end"] > gap:
                        r["state"] = "idle"
                    elif r["state"] == "idle":      # the loop has an ongoing event this board did not see start
                        r["state"] = "ongoing" if ev.get("count", 1) > 1 else "alerted"

    def snapshot(self) -> list[dict]:
        with self._lock:
            self.refresh()
            return copy.deepcopy(list(self.rows.values()))

    def changed(self) -> list[dict]:
        """The rows that differ from what was last handed out, and the removal notes ({"key", "removed": True}) of rows that went."""
        with self._lock:
            self.refresh()
            out = []
            for k, r in self.rows.items():
                s = json.dumps(r, sort_keys=True)
                if self.sent.get(k) != s:
                    self.sent[k] = s
                    out.append(copy.deepcopy(r))
            for k in [k for k in self.sent if k not in self.rows]:
                del self.sent[k]
                out.append({"key": k, "removed": True})
            return out
