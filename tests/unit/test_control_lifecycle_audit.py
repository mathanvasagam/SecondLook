"""Audit R2 H1 and R4 item 5 (lv-control, control/jobs.py): the dead-man probe runs inside the Start job's loop (the reaper skips a
running job) and its count is reset per session; a wake writes `live.woke`; a low-budget stop says `stop_reason: "budget"`."""
from test_control_t225 import Clock, Env, fast_cfg, ready_env

from secondlook.control import jobs as J


class LoopEnv(Env):
    """A session that reaches ready and runs: each wait moves the clock 20 s; the lv-live health probe is `self.healthy`."""

    def __init__(self, tmp_path, **cfg):
        clock = Clock()
        super().__init__(tmp_path, clock=clock, probe=lambda url, key: True, cfg=fast_cfg(ready_timeout_s=1e6, **cfg),
                         wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
        self.sent: list[str] = []
        self.mgr.alert = self.sent.append
        self.healthy = True
        self.health_probes = 0

        def health(url):
            self.health_probes += 1
            return self.healthy
        self.mgr.health_probe = health


def test_dead_man_runs_in_the_start_loop(tmp_path):
    e = LoopEnv(tmp_path)
    ready_env(e)
    e.healthy = False
    assert e.post("/api/c/start", {"minutes": 30}).status_code == 202
    e.wait_job()
    assert e.health_probes >= J.DEADMAN_FAILS      # 30 min of session, a probe every DEADMAN_POLL_S
    assert len(e.sent) == 1 and "not answering" in e.sent[0]
    assert [r["who"] for r in e.mgr.audit_tail() if r["what"] == "service_health"] == ["start job"]


def test_dead_man_count_is_reset_at_start_and_stop(tmp_path):
    e = LoopEnv(tmp_path)
    ready_env(e)
    e.store.put_json(J.DEADMAN, {"fails": 5, "alerted": True, "since": 1.0})      # a stale outage of an earlier session
    assert e.post("/api/c/start", {"minutes": 10}).status_code == 202
    e.wait_job()
    assert e.sent == []      # healthy: no false "answers again" from the stale record
    assert e.store.get_json(J.DEADMAN) is None      # the stop leaves no count for the next session


def test_a_low_budget_stop_says_budget(tmp_path):
    e = LoopEnv(tmp_path, spend_check_s=30.0)
    ready_env(e)
    calls = {"n": 0}
    real = e.mgr.spend

    def spend(fresh=False):
        calls["n"] += 1
        d = real(fresh)
        return d if calls["n"] == 1 else {**d, "left": 0.5}      # enough to start, then nearly nothing
    e.mgr.spend = spend
    assert e.post("/api/c/start", {"minutes": 30}).status_code == 202
    e.wait_job()
    live = e.mgr.live_state()
    assert live["state"] == "stopped" and live["stop_reason"] == "budget" and "budget low" in live["error"]


def test_a_wake_marks_the_session_woke_until_it_stops(tmp_path):
    e = LoopEnv(tmp_path)
    ready_env(e)
    e.post("/api/c/idle", {"minutes": 15})
    e.mgr.set_live(state="stopped", stop_reason=J.IDLE_REASON)
    e.mgr.wait = lambda s: e.mgr.cancel.wait(s)      # the woken session runs until Stop
    assert e.mgr.wake("bridge") == {"state": "starting", "woke": True}
    assert e.mgr.live_state()["woke"] is True
    e.mgr.stop_live("t")
    e.wait_job()
    assert e.mgr.live_state()["woke"] is False
    e.mgr.wait = lambda s: e.mgr.cancel.wait(s)
    assert e.post("/api/c/start", {"minutes": 30}).status_code == 202      # a Start by hand is not a wake
    assert e.mgr.live_state()["woke"] is False
    e.mgr.stop_live("t")
    e.wait_job()
