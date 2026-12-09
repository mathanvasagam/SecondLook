"""T343: person-check re-arm after an early alert (F05 C1-C5, C13 partly) and unknown person checks (F04 C2b, loop half).

Ported from the verification record `logs/audit_verify/F05/test_f05.py` (helpers from `f05_common.py`, `base40_offline.py`).
Stored rows are replayed through the real `WatchLoop._pc_decide` / `_event_seen` / `_emit_alert` (no copy of the decision code).
A test whose stored log folder is absent is skipped with the reason. A `*_holds` test pins a stored number or the behaviour of an
explicitly named older form; the other tests assert the T343 behaviour. Send-back 1: neither after_alert arm passed Decision 53
against the live below form (calib4 selection, dev confirmation), so the live default stays "below"; "after_alert" in the loop is the
opt-in grow arm (a fire inside an open event grows it) and `events.REARM_AFTER_ALERT_DROP` the replay-only drop arm.
"""
from __future__ import annotations

import json
import pathlib
import types

import pytest
from test_attrib_periodic import pc_loop, tick
from test_watch import FakeClock, Stub, js
from test_watch_confirm import DistinctBuf

from secondlook.eval import events as EV
from secondlook.watch import confirm as C
from secondlook.watch import held as H
from secondlook.watch.loop import EVENT_GAP_S, FrameBuffer, WatchCfg, WatchLoop

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
DEV_ROWS = LOGS / "t273/judge_full/judge_full/rows.jsonl"      # M172 dev rows (model bac4b_v2)
C4_ROWS = LOGS / "t119/v2_calib4/rows.jsonl"                   # calib4 rows
BASE40 = LOGS / "t290/gpu/base40"
CLIPS = LOGS / "ava/clips_dev"
PM = BASE40 / "PmElx9ZVByw_1334.pair.events.jsonl"
THR = 0.8
WINDOW_S = 4.0
DRINK = ("drinking", "Is someone drinking?")


def need(*paths: pathlib.Path) -> None:
    for p in paths:
        if not p.exists():
            pytest.skip(f"stored log absent: {p.relative_to(ROOT)}")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith(("LV_", "SECONDLOOK_")):
            monkeypatch.delenv(k, raising=False)


# ------------------------------------------------------------------ replay harness (f05_common, ported)
class Clk:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


# live = the deployed live server: the default `rearm_mode` with the 6 s event layer; live_below = the same rule named explicitly
# (the live form before and after T343); grow = the opt-in after_alert arm with the 6 s event layer (`EV.REARM_AFTER_ALERT_GROW`);
# batch = run_watch without --event-gap-s and the below re-arm (base40); old = after_alert with a 4 s minimum gap (pre-T291 offline)
FORMS = {"live": {"event_gap_s": EVENT_GAP_S},
         "live_below": {"event_gap_s": EVENT_GAP_S, "rearm_mode": "below"},
         "grow": {"event_gap_s": EVENT_GAP_S, "rearm_mode": "after_alert"},
         "batch": {"event_gap_s": None, "rearm_mode": "below"},
         "old": {"event_gap_s": None, "rearm_mode": "after_alert", "min_alert_gap_s": 4.0}}


def decide_loop(form: str):
    ev: list = []
    loop = WatchLoop(types.SimpleNamespace(), Clk(), FrameBuffer(), ev.append, attrib="bac", attrib_thr=THR,
                     person_check="periodic", person_check_s=2.0, rearm_s=4.0, held=H.Held(), **FORMS[form])
    return loop, ev


def _win(t):
    return {"end": t, "frames": [], "sentence": None, "ready": False, "sent": set(), "labels": [], "queued": False}


def step(loop, label, t, p) -> None:
    """The tail of `WatchLoop._pc_request`: p >= thr inside an open event -> `_event_seen` (grows it, also on a fire); else a
    fire -> `_emit_alert` (what `_pc_alert` calls; grounding off). `test_grow_in_the_real_person_check_path` runs the real one."""
    fire = loop._pc_decide(label, t, p)
    if p >= loop.attrib_thr and loop._event_seen(label, t, p):
        return
    if fire:
        loop._emit_alert({"t": t, "label": label, "p_yes": p, "source": "person_check"},
                         {"sentence": None, "t_window_end": t, "_win": _win(t)})


def mirror(series: dict, cfg):
    """The offline mirror `events.Rearm` (the drop arm exists only here): [(label, t, p)] of the alerts."""
    rr = EV.Rearm(THR, cfg)
    return [(lb, t, p) for lb, pts in series.items() for t, p in sorted(pts) if rr.step(lb, t, p)]


def replay(series: dict, form: str):
    loop, ev = decide_loop(form)
    for label, pts in series.items():
        for t, p in sorted(pts):
            step(loop, label, t, p)
    return [(e["label"], e["t"], e["p_yes"]) for e in ev if e["type"] == "alert"], ev


def overlap(t, start, end, window_s=WINDOW_S):
    return max(0.0, min(t, end) - max(t - window_s, start))


def read_rows(path, model=None):
    out = []
    for line in pathlib.Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if model is None or r.get("model") == model:
                out.append(r)
    return out


def rows_series(rows):
    ser, tgt = {}, {}
    for r in rows:
        ser.setdefault(f"{r['clip']}|{r['person']}", []).append((float(r["t"]), float(r["p_yes"])))
        if r["is_target"]:
            tgt[r["clip"]] = (str(r["person"]), float(r["target_t0"]), float(r["target_t1"]))
    return ser, tgt


def hit_clips(alerts, tgt):
    out = {}
    for label, t, _p in sorted(alerts, key=lambda a: a[1]):
        clip, person = label.split("|")
        if clip in tgt and person == tgt[clip][0] and overlap(t, tgt[clip][1], tgt[clip][2]) >= 1.0 - 1e-9:
            out.setdefault(clip, t)
    return out


def lost_analysis(rows, live="live"):
    """Old (after_alert 4 s) vs a live form on the same rows: hits, lost, gained, and the lost clips an early live target alert
    (window overlap < 1 s, before the old hit) blocks, with the live loop's state at the old hit time."""
    ser, tgt = rows_series(rows)
    old_h = hit_clips(replay(ser, "old")[0], tgt)
    live_al, _ = replay(ser, live)
    live_h = hit_clips(live_al, tgt)
    lost = sorted(set(old_h) - set(live_h))
    per = {}
    for c in lost:
        person, t0, t1 = tgt[c]
        lab = f"{c}|{person}"
        early = [t for lb, t, _ in live_al if lb == lab and t <= old_h[c] and overlap(t, t0, t1) < 1.0]
        loop, _ev = decide_loop(live)
        at = None
        for t, p in sorted(ser[lab]):
            if t == old_h[c]:
                fire = loop._pc_decide(lab, t, p)
                at = "fired_but_event_open" if fire and loop._event_ongoing(lab, t) else ("disarmed" if not fire else "fired")
                break
            step(loop, lab, t, p)
        per[c] = {"early": early, "at_old_hit": at, "mechanism": bool(early) and at in ("disarmed", "fired_but_event_open")}
    return {"clips": len(tgt), "old_hits": len(old_h), "live_hits": len(live_h), "lost": len(lost),
            "gained": len(set(live_h) - set(old_h)), "lost_by_early_alert": sum(v["mechanism"] for v in per.values()), "per_lost": per}


def scored(rows, form):
    """T291 counts (`events.count`, identity gt) of the alerts the real loop emits on the stored rows under `form`."""
    ser, _ = rows_series(rows)
    al, _ = replay(ser, form)
    keys = {(lb, t) for lb, t, _ in al}
    alert_rows = [r for r in rows if (f"{r['clip']}|{r['person']}", float(r["t"])) in keys]
    assert len(alert_rows) == len(keys)
    return EV.count([EV.offline_alert(r) for r in alert_rows], {r["clip"] for r in rows})


# ------------------------------------------------------------------ requirement 1 (F05 C1): one rule, live loop and offline mirror
def test_r1_live_rule_stays_below_by_decision_53():
    """Send-back 1: the after_alert arms did not pass Decision 53 (`test_decision_53_after_alert_arms_not_adopted`), so the live
    default and `REARM_LIVE` stay the below form with the 6 s event layer; the new arms are named and opt-in."""
    loop, _ = decide_loop("live")
    assert loop.rearm_mode == "below" and loop.event_gap_s == EVENT_GAP_S == 6.0
    assert (EV.REARM_LIVE.rearm_mode, EV.REARM_LIVE.event_gap_s, EV.REARM_LIVE.min_alert_gap_s) == ("below", 6.0, 0.0)
    assert EV.REARM_LIVE == EV.REARM_LIVE_BELOW_T292 == EV.REARM_FORMS["live_gap_6s"] == EV.RearmCfg(rearm_s=4.0, event_gap_s=6.0)
    assert EV.REARM_ARMS_T343["after_alert_gap_6s_grow"] == EV.RearmCfg(rearm_s=4.0, event_gap_s=6.0, rearm_mode="after_alert")
    assert EV.REARM_ARMS_T343["after_alert_gap_6s_drop"] == EV.RearmCfg(rearm_s=4.0, event_gap_s=6.0, rearm_mode="after_alert",
                                                                    in_event="drop")
    assert set(EV.REARM_FORMS) == {"after_alert_4s", "batch_below_4s", "live_gap_6s"}
    assert EV.LIVE_EVENT_GAP_S == EVENT_GAP_S
    lp = WatchLoop(types.SimpleNamespace(), Clk(), FrameBuffer(), lambda e: None)
    assert lp.rearm_mode == EV.REARM_LIVE.rearm_mode
    with pytest.raises(ValueError):
        EV.Rearm(THR, EV.RearmCfg(in_event="keep"))


SEQ = [(4, 0.9), (6, 0.1), (8, 0.9), (10, 0.9), (12, 0.9)]


def test_r1_after_alert_arms_on_an_in_span_sighting():
    """One high check, one low, then the action. Grow arm (the loop's after_alert): the in-span fires fall inside the early
    alert's open event and grow it (event_update at 8, 10, 12, no second alert), as the event layer does for every sighting.
    Drop arm (replay only): the fires are dropped without growing the event, so it closes and 12 alerts."""
    loop, ev = decide_loop("grow")
    for t, p in SEQ:
        step(loop, "r", t, p)
    assert [e["t"] for e in ev if e["type"] == "alert"] == [4]
    assert [(e["t"], e["count"]) for e in ev if e["type"] == "event_update"] == [(8, 2), (10, 3), (12, 4)]
    assert [t for _, t, _ in mirror({"r": SEQ}, EV.REARM_AFTER_ALERT_GROW)] == [4]
    assert [t for _, t, _ in mirror({"r": SEQ}, EV.REARM_AFTER_ALERT_DROP)] == [4, 12]
    assert [t for _, t, _ in mirror({"r": SEQ}, EV.REARM_LIVE)] == [4]


def test_grow_in_the_real_person_check_path():
    """`_pc_request` itself: a continuous action under the after_alert arm alerts once and then grows its event every check
    (`event_update`), never a new alert while the event is open; `pc_stats["alerts"]` and `person_counts` count the alerts that
    were emitted. A new alert comes only once the event has closed (more than event_gap_s without a sighting)."""
    be, ev, loop, clk = pc_loop({"P1": 0.9}, thr=0.8, rearm_s=4.0)
    loop.rearm_mode, loop.event_gap_s = "after_alert", EVENT_GAP_S
    tick(loop, clk)
    for _ in range(5):
        tick(loop, clk, 2.0)
    alerts = [e for e in ev if e["type"] == "alert"]
    assert len(alerts) == 1 and len([e for e in ev if e["type"] == "event_update"]) == 5
    assert loop.pc_stats["alerts"] == 1 and loop.person_counts["P1"]["alerts"] == 1
    be.attrib_answers = {"P1": 0.1}
    for _ in range(4):
        tick(loop, clk, 2.0)                       # 8 s low: the event closes (its last sighting is more than 6 s back)
    be.attrib_answers = {"P1": 0.9}
    tick(loop, clk, 2.0)
    assert len([e for e in ev if e["type"] == "alert"]) == 2
    assert loop.pc_stats["alerts"] == 2 and loop.person_counts["P1"]["alerts"] == 2


def test_dropped_alert_is_not_counted():
    """An alert the event layer drops (event still open) is not counted in `pc_stats["alerts"]` / `person_counts`."""
    _be, ev, loop, _clk = pc_loop({"P1": 0.9}, thr=0.8, rearm_s=4.0)
    loop.event_gap_s = EVENT_GAP_S
    lab = next(w.label for w in loop.items if w.scope == "P1")
    loop._event_open(lab, 8.0)                     # an event of this rule seen 2 s before the alert: still open
    loop._pc_alert(lab, "P1", 10.0, 0.9, 0.01)
    assert not [e for e in ev if e["type"] == "alert"]
    assert loop.pc_stats["alerts"] == 0 and loop.person_counts.get("P1", {}).get("alerts", 0) == 0


def test_c1_below_form_needs_four_below_checks_and_one_high_resets_holds():
    """The older below form (still selectable) keeps its rule: 6 s below at 2 s checks, any high check resets the run."""
    loop, _ = decide_loop("live_below")
    assert [t for t, p in [(4, 0.9), (6, 0.1), (8, 0.1), (10, 0.1), (12, 0.1), (14, 0.9)] if loop._pc_decide("r", t, p)] == [4, 14]
    loop, _ = decide_loop("live_below")
    assert [t for t, p in [(4, 0.9), (6, 0.1), (8, 0.1), (10, 0.1), (12, 0.9)] if loop._pc_decide("r", t, p)] == [4]
    loop, _ = decide_loop("live_below")
    seq = [(4, 0.9), (6, 0.1), (8, 0.85), (10, 0.1), (12, 0.1), (14, 0.1), (16, 0.1), (18, 0.9)]
    assert [t for t, p in seq if loop._pc_decide("r", t, p)] == [4, 18]
    loop, _ = decide_loop("batch")
    assert [t for t, p in [(4, 0.9), (6, 0.1), (8, 0.1), (10, 0.1), (12, 0.9)] if loop._pc_decide("r", t, p)] == [4, 12]


# ------------------------------------------------------------------ requirement 2 (F05 C2): PmElx9ZVByw_1334
def _pm():
    need(PM, CLIPS / "PmElx9ZVByw_1334.json")
    evs = [json.loads(x) for x in PM.read_text().splitlines() if x.strip()]
    p2 = [(e["t"], e["p_yes"]) for e in evs if e["type"] == "person_check" and e["person"] == "P2"]
    return evs, p2, json.loads((CLIPS / "PmElx9ZVByw_1334.json").read_text())["target"]


def test_c2_pmelx_stored_numbers_holds():
    evs, p2, tg = _pm()
    assert p2 == [(4.0, 0.9105), (6.0, 0.4185), (8.0, 0.9732), (10.0, 0.991), (12.0, 0.9994)]
    assert [(e["t"], e["person"], round(e["p_yes"], 3)) for e in evs if e["type"] == "alert"] == [(4.0, "P2", 0.911)]
    assert not [e for e in evs if e["type"] == "event_update"]
    assert (tg["start"], tg["end"]) == (7.5, 11.5) and overlap(4.0, 7.5, 11.5) == 0.0
    for form in ("live_below", "live"):                # the live form (before and after T343): the in-span readings grow the event
        al, ev = replay({"P2": p2}, form)
        assert [t for _, t, _ in al] == [4.0] and [e["t"] for e in ev if e["type"] == "event_update"] == [8.0, 10.0, 12.0]


def test_c2_pmelx_in_span_reading_under_the_arms():
    """Requirement 2 holds only for the drop arm (replay only, not adopted): 12.0 alerts and overlaps the span 7.5-11.5 by 3.5 s.
    The grow arm (the loop's after_alert) grows the early alert's event at 8, 10 and 12, like the live form."""
    _evs, p2, tg = _pm()
    al = mirror({"P2": p2}, EV.REARM_AFTER_ALERT_DROP)
    assert [t for _, t, _ in al] == [4.0, 12.0] and [t for _, t, _ in al if overlap(t, tg["start"], tg["end"]) >= 1.0] == [12.0]
    al, ev = replay({"P2": p2}, "grow")
    assert [t for _, t, _ in al] == [4.0] and [e["t"] for e in ev if e["type"] == "event_update"] == [8.0, 10.0, 12.0]
    assert [t for _, t, _ in mirror({"P2": p2}, EV.REARM_AFTER_ALERT_GROW)] == [4.0]


# ------------------------------------------------------------------ requirement 3 (F05 C3-C5): no hit lost to an early alert
def _base40(form):
    need(BASE40 / "report.json", CLIPS)
    rep = json.loads((BASE40 / "report.json").read_text())
    out = {"ran": 0, "hits": 0, "missed": [], "replay_matches_stored": True, "mechanism": {}, "rescued": {}}
    for c in rep["clips"]:
        pr = c.get("pair") or {}
        if not pr or pr.get("skipped") or pr.get("failed") or "hit" not in pr:
            continue
        out["ran"] += 1
        clip, lab = c["clip"], pr["target_label"]
        gt = json.loads((CLIPS / f"{clip}.json").read_text())["target"]
        evs = [json.loads(x) for x in (BASE40 / f"{clip}.pair.events.jsonl").read_text().splitlines() if x.strip()]
        ser: dict = {}
        for e in evs:
            if e["type"] == "person_check":
                ser.setdefault(e["person"], []).append((float(e["t"]), float(e["p_yes"])))
        stored = sorted((e["person"], float(e["t"])) for e in evs if e["type"] == "alert")
        if sorted((lb, t) for lb, t, _ in replay(ser, "batch")[0]) != stored:
            out["replay_matches_stored"] = False
        if pr["hit"]:
            out["hits"] += 1
            continue
        out["missed"].append(clip)
        tgt = sorted(ser.get(lab, []))
        mine = [t for lb, t in stored if lb == lab]
        early = [t for t in mine if not (gt["start"] - 1.0 <= t <= gt["end"] + 1.0)]
        inspan = [(t, p) for t, p in tgt if p >= THR and gt["start"] - 1.0 <= t <= gt["end"] + 1.0 and t not in mine]
        if early and inspan:
            out["mechanism"][clip] = inspan
            al = mirror({lab: tgt}, form) if isinstance(form, EV.RearmCfg) else replay({lab: tgt}, form)[0]
            out["rescued"][clip] = [t for _, t, _ in al if overlap(t, gt["start"], gt["end"]) >= 1.0]
    return out


# grow arm against the old 4 s form (old hits, grow hits, lost, gained): growing the early event into the span recovers none of the
# drop arm's 7 dev / 15 calib4 losses; it loses as many as the live form (dev 10 of 24, calib4 26 of 77, one fewer than live's 27)
GROW_LOST = {"dev": (24, 14, 10, 0), "calib4": (77, 51, 26, 0)}
REPLAYED = {("dev", "live"): (14, 12, 3, 3), ("dev", "grow"): (14, 12, 3, 3), ("dev", "drop"): (17, 13, 4, 4),
            ("calib4", "live"): (50, 45, 21, 34), ("calib4", "grow"): (51, 45, 22, 34), ("calib4", "drop"): (63, 49, 27, 36)}
MECH = ["-OyDO1g74vc_1359", "1ReZIMmD_8E_1543", "LrDT25hmApw_1294", "PmElx9ZVByw_1334"]


def test_c3_base40_4_of_17_missed_holds():
    r = _base40("old")
    assert r["replay_matches_stored"] and r["ran"] == 36 and r["hits"] == 19 and len(r["missed"]) == 17
    assert sorted(r["mechanism"]) == MECH and all(r["rescued"][c] for c in MECH)


def test_c3_base40_early_alert_no_longer_disarms_the_rule():
    """On the 4 base40 clips the in-span readings pass `_pc_decide` under the after_alert arm (the early alert never leaves the
    rule disarmed). The grow arm turns every such fire into growth of the early alert's open event, so none of the 4 alerts in
    the span; the drop arm (replay only) alerts in the span on 2 of them (LrDT25hmApw_1294, PmElx9ZVByw_1334)."""
    r = _base40("grow")
    assert sorted(r["mechanism"]) == MECH
    need(BASE40 / "report.json")
    for clip in MECH:
        lab = next(c["pair"]["target_label"] for c in json.loads((BASE40 / "report.json").read_text())["clips"] if c["clip"] == clip)
        evs = [json.loads(x) for x in (BASE40 / f"{clip}.pair.events.jsonl").read_text().splitlines() if x.strip()]
        loop, _ev = decide_loop("grow")
        inspan = {t for t, _p in r["mechanism"][clip]}
        fired = {}
        for e in sorted((e for e in evs if e["type"] == "person_check" and e["person"] == lab), key=lambda e: e["t"]):
            t, p = float(e["t"]), float(e["p_yes"])
            if t in inspan:
                fired[t] = loop._pc_state.get(lab, {"armed": True})["armed"] or loop.rearm_mode == "after_alert"
            step(loop, lab, t, p)
        assert fired and all(fired.values()), (clip, fired)
    assert {c for c in MECH if r["rescued"][c]} == set(), r["rescued"]
    d = _base40(EV.REARM_AFTER_ALERT_DROP)
    assert {c for c in MECH if d["rescued"][c]} == {"LrDT25hmApw_1294", "PmElx9ZVByw_1334"}, d["rescued"]


def test_c4_c5_dev_10_of_24_and_calib4_27_of_77_holds():
    need(DEV_ROWS, C4_ROWS)
    dev = lost_analysis(read_rows(DEV_ROWS, "bac4b_v2"), live="live_below")
    c4 = lost_analysis(read_rows(C4_ROWS), live="live_below")
    assert (dev["clips"], dev["old_hits"], dev["live_hits"], dev["lost"], dev["gained"]) == (40, 24, 14, 10, 0)
    assert (c4["clips"], c4["old_hits"], c4["live_hits"], c4["lost"], c4["gained"]) == (167, 77, 50, 27, 0)
    assert dev["lost_by_early_alert"] == 10 and c4["lost_by_early_alert"] == 27


def test_c3_c5_no_hit_lost_to_a_disarmed_rule_after_an_early_alert():
    """Under the after_alert grow arm F05's mechanism (the rule still disarmed by `_pc_decide` at the old hit time) is gone on dev
    and calib4: every hit still lost against the old 4 s form is a fire inside the early alert's open event, which grows it."""
    need(DEV_ROWS, C4_ROWS)
    got = {}
    for name, path, model in (("dev", DEV_ROWS, "bac4b_v2"), ("calib4", C4_ROWS, None)):
        r = lost_analysis(read_rows(path, model), live="grow")
        disarmed = sorted(c for c, v in r["per_lost"].items() if v["at_old_hit"] == "disarmed")
        assert not disarmed, (name, disarmed)
        assert {v["at_old_hit"] for v in r["per_lost"].values()} <= {"fired_but_event_open"}
        got[name] = (r["old_hits"], r["live_hits"], r["lost"], r["gained"])
    print("old hits, grow hits, lost, gained:", got)
    assert got == GROW_LOST


KEYS = ("hits", "false_target", "wrong_person", "false_other")


def _counts(rows, cfg):
    c = EV.count([EV.offline_alert(r) for r in EV.replay_rows(rows, lambda r: r["p_yes"], THR, cfg)], {r["clip"] for r in rows})
    return c


def test_c3_c5_replayed_counts_of_each_form():
    """hits / false_target / wrong_person / false_other of the real loop on the stored rows, equal to the offline mirror, for the
    live form and the grow arm; the drop arm is the mirror only (the first T343 numbers: dev 17 / 13 / 4 / 4, calib4 63 / 49 / 27 / 36)."""
    need(DEV_ROWS, C4_ROWS)
    got = {}
    for name, path, model in (("dev", DEV_ROWS, "bac4b_v2"), ("calib4", C4_ROWS, None)):
        rows = read_rows(path, model)
        for form, cfg in (("live", EV.REARM_LIVE), ("grow", EV.REARM_AFTER_ALERT_GROW)):
            a, b = scored(rows, form), _counts(rows, cfg)
            assert {k: a[k] for k in KEYS} == {k: b[k] for k in KEYS}, (name, form)
            got[(name, form)] = tuple(a[k] for k in KEYS)
        got[(name, "drop")] = tuple(_counts(rows, EV.REARM_AFTER_ALERT_DROP)[k] for k in KEYS)
    print("replayed (hits, false_target, wrong_person, false_other):", got)
    assert got == REPLAYED


def test_decision_53_after_alert_arms_not_adopted():
    """Decision 53 against the control (the live below form) on the same clips: more hit clips with an exact two-sided sign test
    p < 0.05 on discordant clips, and wrong_person and false_target + false_other each no higher than the control's clip-level
    bootstrap 95% upper bound; selection on calib4, confirmation on dev. Grow fails selection (calib4 1 clip for, 0 against,
    p = 1). Drop passes selection (calib4 13 for, 0 against, p = 0.000244, errors within bounds) but is not confirmed on dev
    (3 for, 0 against, p = 0.25), and it is the form that re-alerts a continuous action every event gap. Neither is adopted."""
    need(DEV_ROWS, C4_ROWS)
    verdict = {}
    for name, path, model in (("calib4", C4_ROWS, None), ("dev", DEV_ROWS, "bac4b_v2")):
        rows = read_rows(path, model)
        clips = sorted({r["clip"] for r in rows})
        ctl = _counts(rows, EV.REARM_LIVE)["per_clip"]
        hi_wp = EV.bootstrap(clips, lambda cs, ctl=ctl: sum(ctl[c]["wrong_person"] for c in cs))["hi"]
        hi_fx = EV.bootstrap(clips, lambda cs, ctl=ctl: sum(ctl[c]["false_target"] + ctl[c]["false_other"] for c in cs))["hi"]
        for arm, cfg in (("grow", EV.REARM_AFTER_ALERT_GROW), ("drop", EV.REARM_AFTER_ALERT_DROP)):
            c = _counts(rows, cfg)
            pr = EV.paired({k: v["hit"] for k, v in c["per_clip"].items()}, {k: v["hit"] for k, v in ctl.items()})
            ok = (pr["a"] > pr["b"] and pr["p"] < EV.ALPHA and c["wrong_person"] <= hi_wp
                  and c["false_target"] + c["false_other"] <= hi_fx)
            verdict[(name, arm)] = (pr["a_only"], pr["b_only"], round(pr["p"], 6), ok)
        verdict[(name, "bounds")] = (hi_wp, hi_fx)
    print("Decision 53 (for, against, p, pass):", verdict)
    assert verdict == {("calib4", "grow"): (1, 0, 1.0, False), ("calib4", "drop"): (13, 0, 0.000244, True),
                       ("calib4", "bounds"): (31.0, 98.0),
                       ("dev", "grow"): (0, 0, 1.0, False), ("dev", "drop"): (3, 0, 0.25, False), ("dev", "bounds"): (7.0, 23.0)}
    adopted = [arm for arm in ("grow", "drop") if verdict[("calib4", arm)][3] and verdict[("dev", arm)][3]]
    assert adopted == [] and EV.REARM_LIVE.rearm_mode == "below"


# ------------------------------------------------------------------ requirement 4 (F05 C13, partly): late confirm answer
class SyncConfirm:
    """The ConfirmService surface `_hold` / `poll_confirms` use; answers are released by the test, in the window thread."""

    def __init__(self):
        self.pairs, self.min_p = C.load_pairs(), C.MIN_P
        self.jobs, self.ready = [], []

    def submit(self, token, key, jpegs, times, questions, end=None):
        self.jobs.append({"token": token, "questions": list(questions), "end": end})

    def poll(self, wait_s=0.0):
        out, self.ready = self.ready, []
        return out

    def outstanding(self):
        return 0

    def answer(self, token, p):
        self.ready.append((token, {"p_yes": [p]}, None))


class ClearBuf(DistinctBuf):
    def clear(self):
        pass


def wloop():
    clock = FakeClock()
    cur = {"p": 0.1}
    st = Stub(clock, {"w": js("replace", [DRINK])}, yes=lambda q, k: cur["p"])
    ev: list = []
    sc = SyncConfirm()
    loop = WatchLoop(st, clock, ClearBuf(clock.now()), ev.append, WatchCfg(need_yes=1), confirm=sc, confirm_scope="all",
                     policy="while", event_gap_s=EVENT_GAP_S, held=H.Held())
    loop.submit("w")
    loop._apply_pending()

    def win(end, p):
        cur["p"] = p
        clock.t = loop.t0 + end
        loop._window(end)
    return loop, sc, ev, win


def _late(answer_at):
    loop, sc, ev, win = wloop()
    win(4, 0.9)
    tok = sc.jobs[-1]["token"]
    for t in (6, 8, 10):
        if t == answer_at:
            sc.answer(tok, 0.95)
            loop.poll_confirms()
        win(t, 0.1)
    if answer_at == 11:
        sc.answer(tok, 0.95)
        loop.poll_confirms()
    win(12, 0.9)
    return loop, sc, ev


def test_c13_prompt_answer_rearms_holds():
    _loop, sc, ev = _late(6)
    assert [e["t"] for e in ev if e["type"] == "alert"] == [4] and len(sc.jobs) == 2


def test_c13_late_answer_counts_no_windows_after_the_alert_end():
    _loop, sc, ev = _late(11)
    assert [e["t"] for e in ev if e["type"] == "alert"] == [4]
    assert len(sc.jobs) == 2, "the NO windows 6-10 after the alert end did not count: the yes at 12 is not a candidate"


def test_c13_no_windows_before_the_alert_end_do_not_rearm():
    from secondlook.watch.loop import while_gate
    h = [(0, 0.1, 0.9), (2, 0.1, 0.9), (4, 0.9, 0.1), (6, 0.1, 0.9), (8, 0.9, 0.1)]
    assert while_gate(h, True, 1, 2, after=4) == (False, True)        # one NO window after 4: still disarmed
    h2 = [*h[:4], (7, 0.1, 0.9), (8, 0.9, 0.1)]
    assert while_gate(h2, True, 1, 2, after=4) == (True, False)       # two NO windows after 4: re-armed, the yes at 8 is a candidate
    assert while_gate(h, True, 1, 2) == (False, True)                 # no alert end given: the trailing run, as before


# ------------------------------------------------------------------ requirement 5 (F04 C2b, loop half): unknown person checks
def test_track_short_is_unknown_not_a_below_check():
    """A disarmed rule (alert at the first check) whose next checks return track_short is not re-armed by them, and a
    track_short check never alerts; a normal below run still re-arms."""
    be, ev, loop, clk = pc_loop({"P1": 0.9}, thr=0.8, rearm_s=4.0)
    loop.rearm_mode = "below"                      # the below form: a p = 0 reading would count toward the re-arm
    tick(loop, clk)
    assert len([e for e in ev if e["type"] == "alert"]) == 1
    be.attrib_fail, be.attrib_fail_n = RuntimeError("attrib: track_short"), None
    for _ in range(4):
        tick(loop, clk, 2.0)
    unk = [e for e in ev if e["type"] == "person_check_unknown"]
    assert len(unk) == 4 and {e["reason"] for e in unk} == {"track_short"} and loop.pc_stats["unknown"] == 4
    assert loop.pc_stats["errors"] == 0 and not [e for e in ev if e["type"] == "attrib_fallback"]
    st = loop._pc_state[next(iter(loop._pc_state))]
    assert st["armed"] is False and st["below_t"] is None
    be.attrib_fail = None
    tick(loop, clk, 2.0)                          # a known high check: still the same event, no alert
    assert len([e for e in ev if e["type"] == "alert"]) == 1


def test_skipped_person_is_unknown_not_p_zero():
    be, ev, loop, clk = pc_loop({"P1": 0.9}, thr=0.8, rearm_s=4.0)
    loop.rearm_mode = "below"
    tick(loop, clk)
    orig = be.attrib

    def skipped(t_end, phrase, people, size=None, **kw):
        orig(t_end, phrase, people, size)
        return {"p_yes": {p: 0.0 for p in people}, "skipped": list(people), "attrib_s": 0.01}
    be.attrib = skipped
    for _ in range(4):
        tick(loop, clk, 2.0)
    st = loop._pc_state[next(iter(loop._pc_state))]
    assert st["armed"] is False and st["below_t"] is None, "the skipped checks were read as p = 0 and re-armed the rule"
    assert [e["reason"] for e in ev if e["type"] == "person_check_unknown"] == ["skipped"] * 4
    assert not [e for e in ev if e["type"] == "person_check" and e["p_yes"] == 0.0]
    be.attrib = orig
    tick(loop, clk, 2.0)
    assert len([e for e in ev if e["type"] == "alert"]) == 1


# ------------------------------------------------------------------ requirement 6: the harness passes the live event gap
def test_harness_passes_the_live_event_gap(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import ava_person_eval as E
    seen = []
    monkeypatch.setattr(E.subprocess, "run", lambda cmd, **kw: seen.append(cmd))
    assert E.event_gap_args(types.SimpleNamespace(event_gap_s=None)) == ["--event-gap-s", "6"] and E.event_gap_args(types.SimpleNamespace(event_gap_s=4.0)) == \
        ["--event-gap-s", "4"]
    gt = {"duration": 15.0, "target": {"phrase": "drinks", "person": "P1", "start": 1.0, "end": 3.0}, "keyframes": []}
    ns = types.SimpleNamespace(rule_at=None, deterministic=True, tail_s=3.0, confirm="modal", timeout_s=5.0, extra=[],
                               attrib="bac", event_gap_s=None, phrase_map=None)
    res = E.run_mode("scene", tmp_path / "c.mp4", gt, tmp_path, ns)
    assert "failed" in res and len(seen) == 1
    i = seen[0].index("--event-gap-s")
    assert seen[0][i + 1] == "6" and "--rearm-s" not in seen[0]


def test_reply_without_the_scope_stays_an_error():
    """A reply that neither scores nor lists the asked person as skipped is malformed: an error (`attrib_fallback`), not unknown."""
    be, ev, loop, clk = pc_loop({"P1": 0.9}, thr=0.8, rearm_s=4.0)
    orig = be.attrib

    def missing(t_end, phrase, people, size=None, **kw):
        orig(t_end, phrase, people, size)
        return {"p_yes": {}, "attrib_s": 0.01}
    be.attrib = missing
    tick(loop, clk)
    assert loop.pc_stats["errors"] == 1 and loop.pc_stats["unknown"] == 0
    assert [e for e in ev if e["type"] == "attrib_fallback"] and not [e for e in ev if e["type"] == "person_check_unknown"]


def test_disarm_end_is_pruned_with_the_disarmed_set():
    """`_disarm_end` follows `_disarmed`: a removed rule, a removed person and a plan without the rule drop its alert end."""
    loop, _sc, _ev, win = wloop()
    win(4, 0.9)
    lab = loop.items[0].label
    loop._disarmed.add(lab)
    loop._disarm_end[lab] = 4.0
    loop._commit([], None, 0.0)
    assert lab not in loop._disarm_end
    for drop in (lambda lp, lab=lab: lp.remove_rule(lab), lambda lp: lp.drop_scope(lp.items[0].scope)):
        loop, _sc, _ev, win = wloop()
        win(4, 0.9)
        lab = loop.items[0].label
        loop._disarmed.add(lab)
        loop._disarm_end[lab] = 4.0
        drop(loop)
        assert lab not in loop._disarm_end and lab not in loop._disarmed
