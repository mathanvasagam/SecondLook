"""Auto-select: an instruction that describes who or what to follow ("track the person in the blue shirt and tell me when he sits")
selects that person or object without a tap.

1. Route (one yes/no read of the proposer, text only, no image): `ROUTE_Q` asks whether the instruction points to one particular person
   or object by how it looks or where it is. The answer is the proposer's P(yes) of its first token (the same logprob read as a watch
   rule's), no text is generated. P(yes) >= `threshold` (LV_AUTO_SELECT_P, default 0.5): go on; else the instruction is planned as
   before (VLM only).
2. Locate (one grounding call of the proposer on the newest frame, as T301's): `LOCATE_Q` asks for the box of that person or object.
3. Select: `focus.select_box` binds the box to a label (P<n>): the tracker box with IoU >= 0.3, else SAM's box (an object, or a person
   the tracker has not boxed yet); from then on the tracker and SAM follow it as after a tap. The instruction goes on as "P<n>: ...".

None found: the user is told to tap instead; more than one box: the user is asked to tap the one meant (no guess).
Pointing without a description ("track this person", "follow me"): no route or locate call; the one person the tracker sees is
selected (`pointing`, `select_pointed`); no one or several in view: the user is told.
LV_AUTO_SELECT=0 turns it off (default on where the camera has a tracker and person focus).
"""
from __future__ import annotations

import contextvars
import os
import re
import time
from dataclasses import dataclass

from secondlook.watch import ground as G

ENV = "LV_AUTO_SELECT"
ENV_P = "LV_AUTO_SELECT_P"
THRESHOLD = 0.5
FRAME_MAX_AGE_S = 2.0          # the newest kept frame must be at most this old
# v2 (after the first GPU run, docs/AUTO_SELECT.md): v1 named only clothing, colour, size and position and missed people described by
# what they carry, use or are doing ("the man with the walking stick", "the lady in the wheelchair")
ROUTE_Q = ('A user typed this instruction for a live camera:\n"{text}"\n'
           "Does the instruction point to one particular person, animal or object that is described (for example by what it "
           "wears, carries, holds or uses, what it is doing now, its looks, or where it is in the picture), so that this one has to "
           "be found and followed in the video? Answer no when it means anyone or anything, a person label such as P1, or no one "
           "in particular. Answer yes or no.")
LOCATE_Q = ('A user typed this instruction for this camera picture:\n"{text}"\n'
            "Locate the one person or object the instruction singles out. Output bbox_2d in JSON; [] if it is not in the picture.")
# a reference to a person label or "the selected person" already says who (focus.split_scope reads it): nothing to locate
_LABEL_REF = re.compile(r"\b(?:P\d+|the selected person|selected person)\b", re.IGNORECASE)


class AutoSelectError(ValueError):
    """Said to the user (a plan_error): nothing found, or more than one candidate."""


@dataclass
class Cfg:
    on: bool = True
    threshold: float = THRESHOLD


def from_env(env=None) -> Cfg:
    env = os.environ if env is None else env
    raw = (env.get(ENV) or "1").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, not {raw!r}")
    p = float(env.get(ENV_P) or THRESHOLD)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{ENV_P} must be between 0 and 1, not {p}")
    return Cfg(on=raw == "1", threshold=p)


def route_prompt(text: str) -> str:
    return ROUTE_Q.format(text=" ".join((text or "").split())[:400])


def locate_prompt(text: str) -> str:
    return LOCATE_Q.format(text=" ".join((text or "").split())[:400])


def needs_check(text: str) -> bool:
    """False when the instruction already names its person (a label, the selected person): no route call."""
    t = " ".join((text or "").split())
    return bool(t) and not _LABEL_REF.search(t) and not _LETTING_GO.match(t)      # "stop following the man in red": nothing to select


# a selection alone ("track the man in the red jacket", "follow the dog"): nothing to watch for, so no rule is planned after it
_RULE_CUE = re.compile(r"\b(?:when|whenever|if|unless|for|tell|alert|notify|let me know|warn|remind|how|what|did|does|is|are)\b",
                       re.IGNORECASE)


def selection_only(text: str) -> bool:
    """True for an instruction that only says whom to follow (no rule cue after the leading verb)."""
    t = " ".join((text or "").split())
    m = re.match(r"^(?:(?:please|also|and|now|then|plus)\s+)*(?:track|follow|select|focus on|keep an eye on|watch|keep watching|keep track of)\s+(.+)$", t,
                 re.IGNORECASE)
    return bool(m) and not _RULE_CUE.search(m.group(1))


# "track this person", "follow me", "keep an eye on him", "tell me when that guy sits": it points, it does not describe. The route
# question asks for a description, so these are read here: the one person in view is meant (more than one: the user is asked to tap).
# "the person" alone counts only as the whole object ("follow the person"): "track the person in the blue shirt" is a description
_POINTING = re.compile(r"\b(?:this|that)\s+(?:person|guy|man|woman|lady|gentleman|boy|girl|kid|child)\b", re.IGNORECASE)
_FOLLOW_VERB = r"^(?:(?:please|also|and|now|then|plus)\s+)*(?:track|follow|select|focus on|keep an eye on|watch|keep watching|keep track of)\s+"
_FOLLOW_PRONOUN = re.compile(_FOLLOW_VERB + r"(?:(?:me|him|her|them)\b|(?:the|this|that|the only|the one)\s+(?:person|one)\s*[.!]?$)",
                             re.IGNORECASE)
_FOLLOW_ME = re.compile(_FOLLOW_VERB + r"me\b", re.IGNORECASE)
# someone not yet in view ("when someone comes in, follow that person"): "that person" refers back to them, not at the picture
_ANYONE = re.compile(r"\b(?:someone|somebody|anyone|anybody|everyone|everybody|no one|nobody|a person|a stranger|people)\b",
                     re.IGNORECASE)
# instructions that end a following: nothing is selected for them
_LETTING_GO = re.compile(r"^(?:please\s+)?(?:stop|forget|remove|unfollow|cancel|clear|drop|no longer|"
                         r"(?:don'?t|do not)\s+(?:follow|track|watch|keep))\b", re.IGNORECASE)


_PERSON_WORD = re.compile(r"\b(?:person|man|woman|guy|lady|gentleman|boy|girl|kid|child|baby|toddler|him|her|them|me|"
                          r"dad|mom|mum|father|mother|grandpa|grandma|grandfather|grandmother|patient|resident)\b", re.IGNORECASE)


_PERSON_NOUN = re.compile(r"\b(?:person|man|woman|guy|lady|gentleman|boy|girl|kid|child|baby|toddler|dad|mom|mum|father|mother|"
                          r"grandpa|grandma|grandfather|grandmother|patient|resident|nurse|someone in|somebody in)\b", re.IGNORECASE)


def describes_a_person(text: str) -> bool:
    """A rule whose description is of a person ("tell me when the man in red sits"), not of an object ("tell me when the dog jumps
    on the sofa"): person nouns only; "me" / "them" in "tell me", "alert them" are not a description."""
    return bool(_PERSON_NOUN.search(" ".join((text or "").split())))


def follows_a_person(text: str) -> bool:
    """A selection alone whose object is a person ("follow the person in the video"): never planned as a rule. When the route finds
    no description in it, the one person in view is meant (several: the user is asked to tap)."""
    t = " ".join((text or "").split())
    return selection_only(t) and not _LETTING_GO.match(t) and bool(_PERSON_WORD.search(t))


def pointing(text: str) -> bool:
    """True when the instruction points at someone without describing them ("track this person", "follow me")."""
    t = " ".join((text or "").split())
    if _LETTING_GO.match(t) or _ANYONE.search(t):
        return False
    return bool(_POINTING.search(t) or _FOLLOW_PRONOUN.match(t))


def says_me(text: str) -> bool:
    return bool(_FOLLOW_ME.match(" ".join((text or "").split())))


def people_in_view(loop) -> list[dict] | None:
    """The tracker's people in its newest result (None: no tracker)."""
    tracks = getattr(loop, "tracks", None)
    if tracks is None:
        return None
    res = tracks.latest() or {}
    return [p for p in res.get("persons") or () if p.get("id") is not None and p["id"] >= 0]


def route(be, text: str, threshold: float = THRESHOLD) -> dict:
    """{"yes", "p_yes", "secs"}: the proposer's yes/no on `route_prompt(text)` (`be.route_yes(prompt) -> (p_yes, p_no)`)."""
    t0 = time.perf_counter()
    y, n = be.route_yes(route_prompt(text))
    p = y / (y + n) if y + n > 0 else 0.0
    return {"yes": p >= threshold, "p_yes": round(p, 4), "secs": round(time.perf_counter() - t0, 4)}


def select(loop, text: str) -> dict:
    """Locate and select the person or object `text` singles out, on the loop's newest frame. -> {"label", "box", "secs", "matched"}.
    AutoSelectError (said to the user) when nothing or more than one is found or there is no fresh frame."""
    be, focus = loop.be, getattr(loop, "focus", None)
    if focus is None or getattr(be, "ground_text", None) is None:
        raise AutoSelectError("This camera cannot select people by description. Tap the person instead.")
    now = loop.clock.now()
    got = [x for x in loop.buf.since(now - FRAME_MAX_AGE_S)]
    if not got:
        raise AutoSelectError("No recent picture to look at. Tap the person instead.")
    t_frame, jpeg = got[-1]
    t0 = time.perf_counter()
    boxes = be.ground_text([jpeg], locate_prompt(text))
    secs = round(time.perf_counter() - t0, 4)
    if not boxes:
        raise AutoSelectError("I could not find who you described in the picture. Tap them instead.")
    if len(boxes) > 1:
        raise AutoSelectError(f"I see {len(boxes)} that fit the description. Tap the one you mean.")
    _people, size = loop._ground_people(t_frame, jpeg)
    if size is None:
        size = _jpeg_size(jpeg)
    box = G.to_pixels(boxes[0], *size)
    label = focus.select_box(t_frame, *box)
    return {"label": label, "box": [round(v, 1) for v in box], "secs": secs}


def _jpeg_size(jpeg: bytes) -> tuple[int, int]:
    import io

    from PIL import Image
    with Image.open(io.BytesIO(jpeg)) as im:
        return im.size


# ---------------------------------------------------------------- who is meant: numbered people, context, names, a question in words
# (3 Dec 2026) The person is picked AMONG the people the tracker already boxes (each drawn with a letter on the frame; one multiple-
# choice read of the proposer, `score_options`), not by a new box matched by overlap: small or overlapping people stay separable.
# Genuinely unclear (no clear winner): one short question in words, answered in words ("the one on the left", "P2", "the second").
# Nobody fits yet: a waiting follow that starts when they appear. Thresholds fixed before any GPU run (to be checked by the real test).
ABOUT: contextvars.ContextVar[str | None] = contextvars.ContextVar("lv_follow_about", default=None)      # the person the page showed
MAX_MARKS = 6
VERIFY_P = 0.5             # the yes/no read on the winner's close-up must agree (a different question form: one wrong read is not enough)
VERIFY_P_WAITING = 0.7     # a waiting follow is re-read each time the people change: a stricter bar against a chance match
VERIFY_Q = ('A user asked a home camera to follow someone: "{text}". This picture is a close-up of one person in the room. '
            "Is this the person they mean?")
PICK_P = 0.6               # the winner's probability ...
PICK_MARGIN = 0.25         # ... and its lead over the second
ASK_MIN_P = 0.15           # candidates named in the question
ASK_TTL_S = 120.0          # an open question is answered within this
PICK_Q = ('A user typed this instruction for this camera picture:\n"{text}"\nThe people in the picture are marked with letters. '
          "Which marked person does the instruction mean?")
PICK_Q_CLOSE = ('A user typed this instruction for a live camera:\n"{text}"\nThe first picture is the whole room; the people in it are '
                "marked with letters. The next pictures are close-ups of the marked people, in this order: {order}. Using the room "
                "for where they are and the close-ups for what they wear, hold or do, which marked person does the instruction mean?")
_LABEL_ONLY = re.compile(_FOLLOW_VERB + r"(P\d+)\s*[.!]?$", re.IGNORECASE)


def label_target(text: str) -> str | None:
    """"track P2" (a name already turned into its label): the label to follow, else None."""
    m = _LABEL_ONLY.match(" ".join((text or "").split()))
    return m.group(1).upper() if m else None


def about_label() -> str | None:
    v = ABOUT.get()
    return v.upper() if isinstance(v, str) and re.fullmatch(r"[Pp]\d{1,2}", v) else None


def position_word(box, w: float) -> str:
    cx = (box[0] + box[2]) / 2.0 / max(1.0, float(w or 1))
    return "on the left" if cx < 0.36 else "on the right" if cx > 0.64 else "in the middle"


def frame_people(loop) -> tuple[bytes | None, list[dict], int, int]:
    """(JPEG, tracker people, w, h) of one moment at FULL camera resolution: the newest camera frame (the tracker works on a smaller
    copy: its boxes are scaled to this frame). People are often small in a room; the tracker's own frame loses the clothing."""
    tracks = getattr(loop, "tracks", None)
    res = (tracks.latest() if tracks is not None else None) or {}
    persons = [p for p in res.get("persons") or () if p.get("id") is not None and p["id"] >= 0]
    buf, clock = getattr(loop, "buf", None), getattr(loop, "clock", None)
    got = buf.since(clock.now() - FRAME_MAX_AGE_S) if buf is not None and clock is not None else []
    jpeg = got[-1][1] if got else None
    if jpeg is None:      # no fresh camera frame (a short stall): the tracker's own frame of these boxes, smaller but the same moment
        recent = getattr(tracks, "recent_frames", None)
        frame = next((f for ft, f in reversed(recent()) if ft == res.get("t")), None) if callable(recent) else None
        if frame is not None:
            import cv2
            ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                return enc.tobytes(), persons, int(frame.shape[1]), int(frame.shape[0])
        return None, persons, int(res.get("w") or 0), int(res.get("h") or 0)
    w, h = _jpeg_size(jpeg)
    tw, th = res.get("w") or w, res.get("h") or h
    sx, sy = w / float(tw), h / float(th)
    if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
        persons = [{**p, "box": [p["box"][0] * sx, p["box"][1] * sy, p["box"][2] * sx, p["box"][3] * sy]} for p in persons]
    return jpeg, persons, int(w), int(h)


def mark_letters(jpeg: bytes, persons: list[dict]) -> bytes | None:
    """The whole frame with each person's box and a letter (A, B, ...) drawn just ABOVE the box (never over the person)."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    for i, p in enumerate(persons):
        x1, y1, x2, y2 = (round(v) for v in p["box"])
        scale = max(0.5, min(1.4, (y2 - y1) / 120))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)
        L = chr(ord("A") + i)
        (tw, th), base = cv2.getTextSize(L, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        top = y1 - th - base - 4
        ty = y1 - base - 2 if top >= 0 else y2 + th + 2      # above the box, else below it
        cv2.rectangle(img, (x1, ty - th - 2), (x1 + tw + 4, ty + base), (0, 220, 255), -1)
        cv2.putText(img, L, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return enc.tobytes() if ok else None


CLOSEUP_H = 336            # each candidate's close-up is scaled to this height (the proposer's input side)


def closeups(jpeg: bytes, persons: list[dict]) -> list[bytes]:
    """A close-up of each person (their box padded by 15%, scaled to CLOSEUP_H): what they wear and hold stays readable however
    small they are in the room."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    out = []
    if img is None:
        return out
    H, W = img.shape[:2]
    for p in persons:
        x1, y1, x2, y2 = p["box"]
        px, py = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        x1, y1, x2, y2 = max(0, int(x1 - px)), max(0, int(y1 - py)), min(W, int(x2 + px)), min(H, int(y2 + py))
        crop = img[y1:max(y1 + 2, y2), x1:max(x1 + 2, x2)]
        s = CLOSEUP_H / max(1, crop.shape[0])
        crop = cv2.resize(crop, (max(8, int(crop.shape[1] * s)), CLOSEUP_H), interpolation=cv2.INTER_CUBIC)
        ok, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        out.append(enc.tobytes() if ok else b"")
    return out


def candidates_of(persons: list[dict], w: int, names: dict | None = None) -> list[dict]:
    """The people as question candidates: {"track_id", "label", "pos", "box"} left to right."""
    names = names or {}
    out = [{"track_id": p["id"], "label": names.get(p["id"]) or p.get("label"), "pos": position_word(p["box"], w),
            "box": [round(v) for v in p["box"]]} for p in sorted(persons, key=lambda p: (p["box"][0] + p["box"][2]) / 2)]
    return out


def pick(loop, text: str, only_ids: set | None = None, verify_p: float = VERIFY_P) -> dict:
    """Which tracked person `text` means, by one multiple-choice read over the lettered frame.
    -> {"kind": "one", "person", "p"} | {"kind": "several", "persons", "probs"} | {"kind": "not_found"} | {"kind": "none_in_view"}."""
    jpeg, persons, w, _h = frame_people(loop)
    if only_ids is not None:
        persons = [p for p in persons if p["id"] in only_ids]
    if not persons or jpeg is None:
        return {"kind": "none_in_view", "w": w}
    def area(p):
        return (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
    persons = sorted(sorted(persons, key=area, reverse=True)[:MAX_MARKS], key=lambda p: (p["box"][0] + p["box"][2]) / 2)
    marked = mark_letters(jpeg, persons)
    if marked is None:
        return {"kind": "none_in_view", "w": w}
    near = closeups(jpeg, persons)
    opts = [f"the person marked {chr(ord('A') + i)}" for i in range(len(persons))]
    t0 = time.perf_counter()
    words = " ".join(text.split())[:400]
    pick_people = getattr(loop.be, "pick_people", None)
    if callable(pick_people) and len(near) == len(persons) and all(near):      # the room and a close-up of each marked person
        probs = list(pick_people(marked, near, PICK_Q_CLOSE.format(text=words, order=", ".join(chr(ord("A") + i)
                                                                                               for i in range(len(persons)))), opts))
    else:
        probs = list(loop.be.score_options([marked], PICK_Q.format(text=words), opts))
    secs = round(time.perf_counter() - t0, 4)
    ps, p_none = probs[:len(persons)], (probs[len(persons)] if len(probs) > len(persons) else 0.0)
    order = sorted(range(len(persons)), key=lambda i: ps[i], reverse=True)
    best = order[0]
    second = ps[order[1]] if len(order) > 1 else 0.0
    base = {"probs": [round(x, 4) for x in ps], "p_none": round(p_none, 4), "secs": secs, "w": w}
    if p_none >= ps[best]:
        return {"kind": "not_found", **base}
    if ps[best] >= PICK_P and ps[best] - second >= PICK_MARGIN:
        check = getattr(loop.be, "person_matches", None)
        if callable(check) and len(near) == len(persons) and near[best]:
            v = float(check(near[best], VERIFY_Q.format(text=words)))
            base["verify_p"] = round(v, 4)
            if v < verify_p:      # the two reads disagree: one person in view -> not found (waiting); several -> asked
                return {"kind": "not_found", **base} if len(persons) == 1 else {
                    "kind": "several", "persons": [persons[i] for i in order[:min(3, len(order))]], **base}
        return {"kind": "one", "person": persons[best], "p": round(ps[best], 4), **base}
    near = [persons[i] for i in order if ps[i] >= ASK_MIN_P] or [persons[i] for i in order[:2]]
    return {"kind": "several", "persons": near if len(near) > 1 else [persons[i] for i in order[:2]], **base}


_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3}


_NOT_AN_ANSWER = re.compile(r"\b(?:when|whenever|if|unless|tell|alerts?|alerting|notify|let me know|warn|remind|track|follow|watch|"
                            r"stop|mute|unmute|pause|resume|snooze|ignore|remove|delete|forget|add|turn|switch|show|how|what|did|"
                            r"sits?|sitting|stands?|standing|falls?|falling|leaves?|leaving|enters?|entering|drinks?|drinking|eats?|"
                            r"eating|sleeps?|sleeping)\b", re.IGNORECASE)


# an answer names a candidate: a label, a side, an order, or a description ("the one ...", "the man in red", "him")
_ANSWER_HINT = re.compile(r"\b(?:P\d{1,2}|left|right|middle|center|centre|first|second|third|fourth|1st|2nd|3rd|4th|one|him|her|"
                          r"the (?:man|woman|guy|lady|boy|girl|kid|child|person)|in (?:the )?\w+|with|wearing)\b", re.IGNORECASE)
_CANCEL = re.compile(r"^(?:cancel|never ?mind|forget it|neither|none|no one|nobody|no|stop)\b", re.IGNORECASE)


def answer_shaped(text: str) -> bool:
    """An answer to "which one?": short, naming a candidate ("the one on the left", "P2", "the second", "the man in red"), and not
    an instruction of its own ("mute alerts for an hour", "pause the kitchen rule")."""
    t = " ".join((text or "").split())
    return 0 < len(t.split()) <= 7 and not _NOT_AN_ANSWER.search(t) and bool(_ANSWER_HINT.search(t)) and not _CANCEL.match(t)


def cancels(text: str) -> bool:
    """"cancel", "never mind", "neither": the open question is dropped."""
    t = " ".join((text or "").split()).rstrip(".!")
    return 0 < len(t.split()) <= 4 and bool(_CANCEL.match(t))


def resolve_choice(text: str, cands: list[dict]) -> dict | None:
    """The candidate an answer names: a label ("P2"), a side ("the one on the left", "right", "middle"), an order ("the second one")
    of the candidates as listed (left to right). None when the answer names none of them (or more than one)."""
    t = " ".join((text or "").lower().split()).rstrip(".!?")
    if not t or len(t.split()) > 10:
        return None
    labels = [c for c in cands if c.get("label") and re.search(rf"\b{re.escape(c['label'].lower())}\b", t)]
    if len(labels) == 1:
        return labels[0]
    for word, pos in (("left", "on the left"), ("right", "on the right"), ("middle", "in the middle"), ("center", "in the middle"),
                      ("centre", "in the middle")):
        if re.search(rf"\b{word}\b", t):
            hit = [c for c in cands if c["pos"] == pos]
            if len(hit) == 1:
                return hit[0]
            if word == "left" and cands:
                return cands[0]
            if word == "right" and cands:
                return cands[-1]
    for word, i in _ORDINALS.items():
        if re.search(rf"\b{word}\b", t) and i < len(cands):
            return cands[i]
    return None


def ask_text(cands: list[dict], what: str = "") -> str:
    parts = [f"{c['label'] or 'someone'} {c['pos']}" for c in cands]
    lead = f"I see {len(cands)} people{what}: " + ", ".join(parts[:-1]) + f" and {parts[-1]}." if len(parts) > 1 else ""
    return f"{lead} Which one? Say for example 'the one {cands[0]['pos'].split()[-1]}'" + (f" or '{cands[0]['label']}'." if cands[0].get("label") else ".")


# ---------------------------------------------------------------- ending a follow ("stop tracking this person", "stop following P2")
_STOP_FOLLOW = re.compile(r"^(?:please\s+)?(?:stop|quit|no longer|don'?t keep|do not keep)\s+(?:following|tracking|watching|track|follow|"
                          r"watch)\s*(.*?)[.!]?$|^(?:please\s+)?(?:unfollow|untrack)\s*(.*?)[.!]?$", re.IGNORECASE)
_ALL = re.compile(r"^(?:everyone|everybody|all|all of them|them all|anyone|anybody|people|both)$", re.IGNORECASE)


def stop_target(text: str) -> str | None:
    """What a "stop following ..." instruction names: "all", a label ("P2"; a name arrives as its label), "pointed" ("this person",
    "him", "me", nothing), "described" (anything else); None when it is not about ending a follow."""
    m = _STOP_FOLLOW.match(" ".join((text or "").split()))
    if not m:
        return None
    rest = (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
    if not rest or re.fullmatch(r"(?:this|that|the)\s+(?:person|one|guy|man|woman|lady|boy|girl|kid|child)|me|him|her|them", rest, re.IGNORECASE):
        return "pointed"
    if _ALL.match(rest):
        return "all"
    lab = re.fullmatch(r"(P\d+)", rest, re.IGNORECASE)
    return lab.group(1).upper() if lab else "described"
