"""Speculative confirm (LV_SPEC_CONFIRM=1, off by default): a window's confirm is submitted before the proposer for the armed rules
whose newest proposer read had p_yes >= LV_SPEC_P; a rule that becomes a candidate reuses it, the others drop it. A deterministic
replay (scripted proposer reads, confirm answers fixed per window end and question) over random score streams with several rules and
an opposite pair gives the same alerts, vetoes, event updates and disarm / re-arm sequence with the switch on and off; a dropped job
leaves no trace; with engines that overlap, the alert's confirm is done earlier."""
from __future__ import annotations

import hashlib
import random
import threading
import time

from test_t344_loop_confirms import ClearBuf
from test_watch import FakeClock, Stub, WatchCfg, js
from test_watch_confirm import CLOSE, DRINK, OPEN

from secondlook.watch import confirm as C
from secondlook.watch import held as H
from secondlook.watch import loop as L
from secondlook.watch.loop import RealClock, WatchLoop

EAT = ("eating", "Is someone eating?")
DECISION_KINDS = {"alert", "vetoed", "confirm_superseded", "attrib_veto", "ground_veto", "alert_suppressed", "alert_quiet",
                  "event_update", "window_error", "decision", "confirm_error_held", "shadow_alert"}
DECISION_KEYS = ("type", "label", "t", "reason", "p_x", "p_y", "opposite", "p_yes")


def _answer(end: float, q: str) -> float:
    """The fake V-JEPA-LM: p_yes of question `q` on the window ending at `end` (whatever else the request asks)."""
    d = hashlib.sha1(f"{end:.3f}|{q}".encode(), usedforsecurity=False).digest()
    return (0.3, 0.6, 0.9, 0.95)[d[0] % 4]


class _Confirm:
    """The confirmer: a job's answer is due before window `due` (the window it was asked for + a scripted delay); with `early`, a
    speculative job is answered while the proposer of its own window still runs (the loop keeps it until `_hold` adopts it)."""

    def __init__(self, delays: list[int], early: list[bool]):
        self.pairs, self.min_p = C.load_pairs(), C.MIN_P
        self.calls = self.skipped_superseded = 0
        self.delays, self.early = delays, early
        self.out: list = []          # [token, questions, end, due window]
        self.ready: list = []
        self.k = 0
        self.redelivered = 0

    def submit(self, token, key, jpegs, times, questions, end=None):
        w_end = 4.0 + 2.0 * self.k
        self.out.append([token, list(questions), w_end, self.k + self.delays[self.k]])

    def _res(self, job):
        return job[0], {"p_yes": [_answer(job[2], q) for q in job[1]]}, None

    def due(self, k: int) -> None:
        keep = []
        for job in sorted(self.out):
            (self.ready.append(self._res(job)) if job[3] <= k else keep.append(job))
        self.out = keep

    def proposer_running(self) -> None:          # the speculative job of this window, answered before the proposer finishes
        if self.early[self.k]:
            for job in [j for j in self.out if j[2] == 4.0 + 2.0 * self.k]:
                self.out.remove(job)
                job.append("early")
                self.ready.append(self._res(job))
                self._early = getattr(self, "_early", {})
                self._early[job[0]] = job

    def redeliver(self, token, res, err):        # back in order: acted on when the same job would be answered with the switch off
        self.redelivered += 1
        self.out.append(self._early.pop(token)[:4])

    def poll(self, wait_s=0.0):
        out, self.ready = self.ready, []
        return out

    def outstanding(self):
        return 0

    def queue_summary(self):
        return None


def _replay(spec: bool, seed: int, n_win: int = 50):
    rng = random.Random(seed)
    rules = [OPEN, CLOSE, DRINK, EAT]
    reads = {q: [rng.choice((0.1, 0.2, 0.35, 0.6, 0.9, 0.9)) for _ in range(n_win)] for _, q in rules}
    delays = [rng.choice((1, 1, 1, 2)) for _ in range(n_win + 1)]
    early = [rng.random() < 0.5 for _ in range(n_win + 1)]
    need = rng.choice((1, 1, 2))
    clock = FakeClock()
    cur = {"k": 0}
    sc = _Confirm(delays, early)

    def yes(q, k):
        sc.proposer_running()
        return reads[q][cur["k"]]
    st = Stub(clock, {"w": js("replace", rules)}, yes=yes)
    ev: list = []
    loop = WatchLoop(st, clock, ClearBuf(clock.now()), ev.append, WatchCfg(need_yes=need), confirm=sc, confirm_scope="all",
                     policy="while", event_gap_s=3.0, held=H.Held())
    loop.spec_on = spec
    loop.submit("w")
    loop._apply_pending()
    arms: list = []
    for k in range(n_win):
        sc.due(k)
        cur["k"] = sc.k = k
        end = 4.0 + 2.0 * k
        clock.t = loop.t0 + end
        loop._window(end)
        arms.append(sorted(loop._disarmed))
    sc.due(10 ** 6)
    loop.poll_confirms()
    seq = [tuple(e.get(x) for x in DECISION_KEYS) for e in ev if e["type"] in DECISION_KINDS]
    stats = {"confirm": dict(loop.confirm_stats), "drop": dict(loop.drop_stats), "scope": dict(loop.scope_stats),
             "vetoes": dict(loop.veto_reasons), "events": sorted(loop._events), "arms": arms, "pending": len(loop.pending)}
    return seq, stats, dict(loop.spec_stats), sc.redelivered


def test_spec_confirm_is_off_by_default():
    clock = FakeClock()
    loop = WatchLoop(Stub(clock), clock, ClearBuf(clock.now()), lambda e: None, WatchCfg())
    assert loop.spec_on is (L.os.environ.get(L.SPEC_ENV, "").strip() == "1") and L.SPEC_P_DEFAULT == 0.3


def test_replay_gives_the_same_decisions_with_and_without_speculation():
    kinds: set = set()
    used = wasted = redelivered = 0
    for seed in range(24):
        a, sa, spec_a, _ = _replay(False, seed)
        b, sb, spec_b, rd = _replay(True, seed)
        assert a == b, seed
        assert sa == sb, seed
        assert spec_a == {"spec_sent": 0, "spec_used": 0, "spec_wasted": 0}
        assert spec_b["spec_sent"] == spec_b["spec_used"] + spec_b["spec_wasted"]
        used, wasted, redelivered = used + spec_b["spec_used"], wasted + spec_b["spec_wasted"], redelivered + rd
        kinds |= {x[0] for x in a}
    assert {"alert", "vetoed", "confirm_superseded", "event_update"} <= kinds, kinds
    assert used > 20 and wasted > 20 and redelivered > 5, (used, wasted, redelivered)


def _one_rule(spec: bool, reads: list[float], answer: float = 0.95):
    from test_t344_loop_confirms import SyncConfirm
    clock = FakeClock()
    cur = {"k": 0}
    st = Stub(clock, {"w": js("replace", [DRINK])}, yes=lambda q, k: reads[cur["k"]])
    ev: list = []
    sc = SyncConfirm()
    loop = WatchLoop(st, clock, ClearBuf(clock.now()), ev.append, WatchCfg(need_yes=1), confirm=sc, confirm_scope="all",
                     policy="while", event_gap_s=3.0, held=H.Held())
    loop.spec_on = spec
    loop.submit("w")
    loop._apply_pending()
    for k in range(len(reads)):
        for j in sc.jobs:
            sc.answer(j["token"], answer)
        sc.jobs = []
        cur["k"] = k
        clock.t = loop.t0 + 4.0 + 2.0 * k
        loop._window(4.0 + 2.0 * k)
    for j in sc.jobs:
        sc.answer(j["token"], answer)
    loop.poll_confirms()
    return loop, ev


def test_a_dropped_speculative_job_leaves_no_trace():
    loop, ev = _one_rule(True, [0.4, 0.1, 0.45, 0.2])     # likely (>= 0.3) but never a candidate: two jobs asked, both dropped
    assert loop.spec_stats == {"spec_sent": 2, "spec_used": 0, "spec_wasted": 2}
    assert [e["type"] for e in ev if e["type"] in DECISION_KINDS] == []
    assert all(v == 0 for v in loop.confirm_stats.values()) and not loop.pending and not loop._spec
    assert not loop._disarmed and not loop._events
    assert all(v == 0 for v in loop.drop_stats.values())
    _off, ev_off = _one_rule(False, [0.4, 0.1, 0.45, 0.2])
    assert [e["type"] for e in ev_off if e["type"] in DECISION_KINDS] == []


def test_an_adopted_job_alerts_once_and_marks_its_submit():
    loop, ev = _one_rule(True, [0.4, 0.9, 0.9])
    alerts = [e for e in ev if e["type"] == "alert"]
    assert [a["t"] for a in alerts] == [6.0] and loop.spec_stats["spec_used"] == 1
    assert alerts[0]["timing"]["spec"] <= 0.0                 # submitted before the proposer was done
    _off, ev_off = _one_rule(False, [0.4, 0.9, 0.9])
    assert [a["t"] for a in ev_off if a["type"] == "alert"] == [6.0]
    assert "spec" not in next(a for a in ev_off if a["type"] == "alert")["timing"]


def test_the_loop_marks_speculative_jobs_and_adopts_the_one_it_uses():
    """Audit R6 item 2: a speculative job is submitted with `speculative=True` (the confirm service ranks it below real jobs and
    drops it when stale); the job a candidate takes is adopted, so it ranks and is kept as a real job from then on."""
    from test_t344_loop_confirms import SyncConfirm

    class _Marked(SyncConfirm):
        def __init__(self):
            super().__init__()
            self.kinds, self.adopted = {}, []

        def submit(self, token, key, jpegs, times, questions, end=None, speculative=False):
            self.kinds[token] = speculative
            super().submit(token, key, jpegs, times, questions, end=end)

        def adopt(self, token):
            self.adopted.append(token)

    import test_t344_loop_confirms as T
    orig = T.SyncConfirm
    T.SyncConfirm = _Marked
    try:
        loop, ev = _one_rule(True, [0.4, 0.9, 0.9])
    finally:
        T.SyncConfirm = orig
    sc = loop.confirm
    assert loop.spec_stats["spec_used"] == 1 and [e["t"] for e in ev if e["type"] == "alert"] == [6.0]
    assert sc.adopted and all(sc.kinds[t] is True for t in sc.adopted)      # the adopted job was sent as speculative
    assert len(sc.adopted) == loop.spec_stats["spec_used"]
    assert sum(sc.kinds.values()) == loop.spec_stats["spec_sent"]           # only speculative jobs carry the flag


# ------------------------------------------------------------------ real threads: the confirm overlaps the proposer
class _SlowProposer(Stub):
    def __init__(self, clock, reads, cost_s):
        super().__init__(clock, {"w": js("replace", [DRINK])})
        self.reads, self.cost_s, self.k = reads, cost_s, 0

    def score_yes(self, frames, q):
        time.sleep(self.cost_s)
        p = self.reads[self.k]
        return p, 1 - p


class _SlowLM:
    """The confirm engine on its own lock (LV_ENGINE_LOCKS): runs beside the proposer."""

    def __init__(self, cost_s):
        self.cost_s, self.lock = cost_s, threading.Lock()

    def confirm(self, jpegs, times, questions, window=None):
        with self.lock:
            time.sleep(self.cost_s)
        return {"p_yes": [0.95 for _ in questions]}


def _timed(spec: bool, prop_s: float = 0.15, conf_s: float = 0.1) -> dict:
    clock = RealClock()
    st = _SlowProposer(clock, [0.4, 0.9], prop_s)
    svc = C.ConfirmService(_SlowLM(conf_s), pairs=C.load_pairs())
    ev: list = []
    try:
        loop = WatchLoop(st, clock, ClearBuf(clock.now() - 10.0), ev.append, WatchCfg(need_yes=1), confirm=svc,
                         confirm_scope="all", policy="while", event_gap_s=3.0, held=H.Held())
        loop.t0 = clock.now() - 10.0
        loop.spec_on = spec
        loop.submit("w")
        loop._apply_pending()
        for k in range(2):
            st.k = k
            loop._window(4.0 + 2.0 * k)
        t_end = time.monotonic() + 5.0
        while (loop.pending or svc.outstanding()) and time.monotonic() < t_end:
            loop.poll_confirms(0.01)
    finally:
        svc.stop()
    alerts = [e for e in ev if e["type"] == "alert"]
    assert len(alerts) == 1, [e["type"] for e in ev]
    return alerts[0]["timing"]


def test_overlapping_engines_bring_the_confirm_answer_forward():
    off, on = _timed(False), _timed(True)
    assert "spec" not in off and on["spec"] < -0.1             # submitted before the proposer of the window started scoring
    gap_off = off["confirm_done"] - off["proposer_done"]
    gap_on = on["confirm_done"] - on["proposer_done"]
    assert gap_off >= 0.09 and gap_on < gap_off - 0.05, (gap_off, gap_on)
