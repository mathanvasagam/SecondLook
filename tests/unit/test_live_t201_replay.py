"""T201: replay of the M128 walking clip through the live gate code (WatchLoop + ConfirmService, confirm_scope "all", policy
"while", the live event gap). The rows are copied from `logs/e2e_inproc/applogs.out` (M128, code at 936d589 + deploy), the window
ends 168 s ... 230 s of the app's clock, i.e. the walking clip LrDT25hmApw_1171 with all three rules on the watch list:
`[ 178.0s] ALERT someone drinking  P(yes)=1.00`, `event_update {...}`, `vetoed {... "p_yes": 0.9149, "p_x": 0.7982 ...}`.

The log has a line only for a window whose proposer p was above 0.5 (an alert, an event_update, or a veto). Every other window
is replayed with p = 0.1 (below the gate; its value was not logged). The confirm p of an alert is not in the log (it passed
MIN_P); the replay answers MIN_P for it, the lowest value that passes. Nothing else is invented.

The M128 walking clip gave 6 alerts, none of them for the clip's own rule (`own_rule_fired` false in all.json): drinking x5,
watching x1. Since T186 the driver puts only the clip's own rule on the watch list, so these 6 alerts do not appear any more.
The gate code is unchanged (loop.py is identical to 936d589; confirm.py changed only in the GPU lock order, T189): the replay
shows the same alerts today."""
import time

from test_watch import FakeClock, Stub, WatchCfg, js
from test_watch_confirm import DistinctBuf

from secondlook.watch import confirm as C
from secondlook.watch.loop import EVENT_GAP_S, WatchLoop

WATCHING = "someone watching"
DRINKING = "someone drinking"
WALKING = "someone walking"
QUESTIONS = {WATCHING: "Is someone watching another person?", DRINKING: "Is someone drinking?", WALKING: "Is someone walking?"}
T_FIRST = 168.0                 # the first window end of the replay (the rule list was complete at 166.8 s)
MISSING_P = 0.1                 # proposer p of a window with no log line

# (window end in the app log, label, kind, proposer p_yes, confirm p_x or None), from logs/e2e_inproc/applogs.out
M128_WALKING_CLIP = [
    (178.0, DRINKING, "alert", 1.0, None),
    (180.0, DRINKING, "update", 0.9997, None),
    (182.0, DRINKING, "update", 0.974, None),
    (190.0, DRINKING, "alert", 1.0, None),
    (192.0, DRINKING, "update", 0.9997, None),
    (194.0, DRINKING, "update", 0.9876, None),
    (194.0, WATCHING, "vetoed", 0.9149, 0.7982),
    (196.0, WATCHING, "alert", 0.99, None),
    (198.0, WATCHING, "update", 0.9983, None),
    (200.0, WATCHING, "update", 0.8808, None),
    (202.0, DRINKING, "alert", 1.0, None),
    (202.0, WATCHING, "update", 0.6225, None),
    (204.0, DRINKING, "update", 0.9997, None),
    (206.0, DRINKING, "update", 0.9876, None),
    (206.0, WATCHING, "update", 0.9241, None),
    (208.0, WATCHING, "update", 0.9924, None),
    (210.0, WATCHING, "update", 0.9978, None),
    (212.0, WATCHING, "update", 0.8808, None),
    (214.0, DRINKING, "alert", 1.0, None),
    (214.0, WATCHING, "update", 0.6225, None),
    (216.0, DRINKING, "update", 0.9997, None),
    (218.0, DRINKING, "update", 0.9876, None),
    (218.0, WATCHING, "update", 0.9241, None),
    (220.0, WATCHING, "update", 0.9924, None),
    (222.0, WATCHING, "update", 0.9978, None),
    (224.0, WATCHING, "update", 0.8808, None),
    (226.0, DRINKING, "alert", 1.0, None),
    (226.0, WATCHING, "update", 0.6225, None),
    (228.0, DRINKING, "update", 0.9997, None),
    (230.0, DRINKING, "update", 0.8176, None),
]
M128_ALERTS = [(178.0, DRINKING), (190.0, DRINKING), (196.0, WATCHING), (202.0, DRINKING), (214.0, DRINKING), (226.0, DRINKING)]
M128_VETOES = [(194.0, WATCHING)]
# The joint gate (proposer p >= 0.90 and confirm p >= 0.55, loop.py `_gates`) was dead when M128 was logged (the proposer p was read
# from a missing key); with it working (main 636dbf2), the 194 s "watching" window (proposer 0.915, confirm 0.798 < min_p 0.8) passes on
# the joint path: one alert 2 s earlier instead of a veto and the 196 s alert. Every other decision is M128's.
JOINT_ALERTS = [(194.0, WATCHING) if a == (196.0, WATCHING) else a for a in M128_ALERTS]
JOINT_VETOES: list = []


class Replay:
    """Proposer and confirm answers by window, from the rows. The loop thread drains the confirms of a window before the next one is
    scored, so the answers arrive in the order the log has them."""

    def __init__(self, rows, labels) -> None:
        self.rows = {(round((t - T_FIRST) / 2) + 1, label): (kind, p, px) for t, label, kind, p, px in rows}
        self.label_of = {QUESTIONS[x]: x for x in labels}
        self.k = 0
        self.loop = self.svc = None

    def yes(self, q: str, k: int) -> float:
        row = self.rows.get((k, self.label_of[q]))
        return row[1] if row else MISSING_P

    def on_score(self, q: str, k: int) -> None:
        t_end = time.monotonic() + 5.0
        while self.svc.outstanding() and time.monotonic() < t_end:
            time.sleep(0.002)
        self.loop.poll_confirms()
        self.k = k

    def p_x(self, q: str) -> float:
        _kind, _p, px = self.rows[(self.k, self.label_of[q])]
        return C.MIN_P if px is None else px


class ReplayConfirmer(C.StubConfirmer):
    def __init__(self, replay: Replay) -> None:
        super().__init__()
        self.replay = replay

    def confirm(self, jpegs, times, questions, window=None) -> dict:
        self.calls.append({"questions": list(questions)})
        return {"p_yes": [self.replay.p_x(q) for q in questions], "sec": 0.0, "encode_sec": 0.0, "mp4_sec": 0.0, "load_sec": 0.0,
                "score_sec": 0.0}


def replay(rows, labels=(WATCHING, DRINKING, WALKING)):
    rp = Replay(rows, labels)
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [(x, QUESTIONS[x]) for x in labels])}, yes=rp.yes)
    st.on_score = rp.on_score
    ev = []
    rp.svc = C.ConfirmService(ReplayConfirmer(rp))
    rp.loop = loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg(need_yes=1), confirm=rp.svc,
                               confirm_scope="all", policy="while", event_gap_s=EVENT_GAP_S)
    loop.submit("w")
    loop.run(until_s=T_FIRST - 164.0 + 62.5)        # windows end at 4, 6, ... : 168 s ... 230 s of the log
    loop.finish_confirms(5.0)
    return ev, loop


def stamped(ev, kind):
    return [(round(e["t"] + 164.0, 1), e["label"]) for e in ev if e["type"] == kind]


def test_walking_clip_gate_gives_the_m128_alerts_through_the_live_code():
    ev, loop = replay(M128_WALKING_CLIP)
    assert stamped(ev, "alert") == JOINT_ALERTS
    assert stamped(ev, "vetoed") == JOINT_VETOES
    joint = next(e for e in ev if e["type"] == "alert" and e["label"] == WATCHING)
    assert joint["confirm"]["gate"]["path"] == "joint" and joint["confirm"]["p_x"] < joint["confirm"]["gate"]["min_p"]
    assert all(e["reason"] == "low_p_yes" and e["p_x"] < C.MIN_P for e in ev if e["type"] == "vetoed")
    assert not [e for e in ev if e["type"] == "alert" and e["label"] == WALKING]       # the clip's own rule never fired (M128 too)
    # T345 (F05 C7/C8): unconfirmed y > n windows no longer emit event_update; M128_WALKING_CLIP had no confirmed updates.
    assert stamped(ev, "event_update") == []
    assert loop.confirm_stats["confirmed"] == 6 and loop.confirm_stats["vetoed"] == 0      # M128: 6 and 1 (the 194 s veto, now joint)


def test_the_same_clip_with_only_its_own_rule_gives_no_alert():
    """The driver since T186: the watch list is the walking rule alone. The rows of the other rules are not asked, the walking rule
    had no proposer p above 0.5 in M128 -> no alert, no veto: 0 alerts is what that rule gave in M128 too."""
    ev, loop = replay([r for r in M128_WALKING_CLIP if r[1] == WALKING], labels=(WALKING,))
    assert [e for e in ev if e["type"] in ("alert", "vetoed", "event_update")] == []
    assert loop.confirm_stats["confirmed"] == 0 and loop.confirm_stats["vetoed"] == 0
