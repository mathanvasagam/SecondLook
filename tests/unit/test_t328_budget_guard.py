"""T328: Budget guard by duration, live partial-hour spend estimate, in-session budget stop, and extend ceiling."""
import pytest
import test_control_t225 as T

import modal_control as MC
from secondlook.control import config as CC
from secondlook.control import jobs as J
from secondlook.control.jobs import Manager

L40S_USD_PER_H = 0.000542 * 3600      # modal.com/pricing: L40S $0.000542/s


def _ready(e, used):
    T.ready_env(e)
    e.runner.spend_value = {"used": used}


@pytest.fixture
def env(tmp_path):
    return T.Env(tmp_path, cfg=T.fast_cfg())


# ---------------------------------------------------------------- Ported F27 reproducers (1c, 2a, 2b, 3b)
def test_c1c_240_min_start_with_3_50_left_is_refused(tmp_path):
    """F27 1c: a 240-min Start with $3.50 left is refused (expected L40S cost alone > $7.80)."""
    e = T.Env(tmp_path, cfg=T.fast_cfg())
    _ready(e, used=46.5)
    assert e.mgr.spend(fresh=True)["left"] == 3.5
    assert L40S_USD_PER_H * 240 / 60 > 3.5
    r = e.post("/api/c/start", {"minutes": 240})
    assert r.status_code == 402
    assert "$" in r.json()["detail"]


def test_c2a_spend_adds_partial_hour_elapsed_cost(tmp_path):
    """F27 2a: _spend_of adds (now - max(last whole hour, started_at)) * rate for running lv-live."""
    clock = T.Clock()
    clock.t = 3600.0 * 300 + 1800.0      # 30 min past the whole hour
    e = T.Env(tmp_path, clock=clock, cfg=T.fast_cfg())
    _ready(e, used=10.0)
    e.mgr.set_live(state="ready", url=T.LIVE_URL, started_at=clock.t - 1800.0, until=clock.t + 1800.0)
    sp = e.mgr.spend(fresh=True)
    assert sp["used"] >= round(10.0 + 0.5 * L40S_USD_PER_H, 2)
    assert sp["left"] <= round(50.0 - (10.0 + 0.5 * L40S_USD_PER_H), 2)


def test_c2b_running_session_is_not_stopped_when_budget_is_gone(tmp_path):
    """F27 2b: when spend crosses the margin while ready, the ready loop stops lv-live early."""
    clock = T.Clock()
    e = T.Env(tmp_path, clock=clock, cfg=T.fast_cfg(ready_timeout_s=1e6),
              wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
    _ready(e, used=44.0)      # $6 left: 60-min Start is allowed
    seen = {}
    real = e.mgr.set_live

    def spy(**kw):
        d = real(**kw)
        if kw.get("state") == "ready":
            seen["ready"] = clock.t
            seen["until"] = d["until"]
            e.runner.spend_value = {"used": 80.0}      # over budget right after Ready
        return d

    e.mgr.set_live = spy
    assert e.post("/api/c/start", {"minutes": 60}).status_code == 202
    e.wait_job()
    ended = [a["result"] for a in e.mgr.audit_tail() if a["what"] == "start"][-1]
    ran_s = clock.t - seen["ready"]
    assert ran_s < seen["until"] - seen["ready"] - 60
    assert "budget" in ended


def test_c3b_extend_past_280_min_lifetime_is_rejected(tmp_path):
    """F27 3b: Start at t0, 200 min later extend(+200) -> 440 min > 240 min ceiling: rejected."""
    e = T.Env(tmp_path, cfg=T.fast_cfg())
    _ready(e, used=10.0)
    t0 = e.clock.t
    e.mgr.set_live(state="ready", url=T.LIVE_URL, started_at=t0, ready_at=t0 + 200, until=t0 + 240 * 60)
    e.clock.t = t0 + 200 * 60
    with pytest.raises(J.JobError) as exc:
        e.mgr.extend(200, "t")
    assert exc.value.status == 400
    assert "total from start" in exc.value.message
    assert MC.START_JOB_TIMEOUT_S - MC.START_JOB_BUFFER_S == 240 * 60


# ---------------------------------------------------------------- Ported F31 B3 tests
def test_B_budget_guard_refuses_a_240_min_start_with_3_01_left(env):
    T.ready_env(env)
    env.runner.spend_value = {"used": 46.99}          # budget 50 (ready_env): $3.01 left
    launched = []
    web = Manager(env.store, env.runner, env.cfg, T.LIVE_KEY, clock=env.clock, log_sink=lambda *_: None, spawner=launched.append)
    with pytest.raises(J.JobError):
        web.start_live(240, "t")                       # 4 h of a GPU container against $3.01
    assert not launched


def test_B_extend_cannot_outlive_the_start_job_timeout(env):
    T.ready_env(env)
    now = env.clock.t
    env.mgr.set_live(state="ready", url=T.LIVE_URL, until=now + 600, started_at=now - 230 * 60)
    with pytest.raises(J.JobError):
        env.mgr.extend(230, "t")                        # until = 240 min from now; lifetime 470 min > START_JOB_TIMEOUT_S/60
    assert MC.START_JOB_TIMEOUT_S == 280 * 60


# ---------------------------------------------------------------- Requirements 1-5 coverage
def test_guard_spend_gpu_rate_and_fallback(tmp_path):
    cfg = CC.load()
    assert cfg.gpu_rate_usd_h("L40S") == pytest.approx(1.9512 + cfg.gpu_margin_usd_h)
    assert cfg.gpu_rate_usd_h("MISSING_GPU") == cfg.gpu_rate_usd_h("L40S")
    assert cfg.gpu_rate_usd_h("A10") < cfg.gpu_rate_usd_h("L40S")

    # A10 is cheaper than L40S: 60 min on A10 needs less than on L40S
    (tmp_path / "a10").mkdir()
    e_a10 = T.Env(tmp_path / "a10", cfg=T.fast_cfg())
    e_a10.mgr.environ = {"LV_LIVE_GPU": "A10"}
    _ready(e_a10, used=45.5)      # $4.50 left: enough for 60m A10 (~$1.25 + $3), not for 60m L40S (~$2.10 + $3)
    e_a10.mgr.guard_spend(60)

    (tmp_path / "l40s").mkdir()
    e_l40s = T.Env(tmp_path / "l40s", cfg=T.fast_cfg())
    e_l40s.mgr.environ = {"LV_LIVE_GPU": "UNKNOWN"}
    _ready(e_l40s, used=45.5)
    with pytest.raises(J.JobError) as exc:
        e_l40s.mgr.guard_spend(60)
    assert exc.value.status == 402 and "estimated" in exc.value.message


def test_spend_partial_hour_clamps_to_last_whole_hour(tmp_path):
    clock = T.Clock()
    clock.t = 3600.0 * 300 + 900.0      # 15 min past the whole hour
    e = T.Env(tmp_path, clock=clock, cfg=T.fast_cfg())
    _ready(e, used=10.0)
    # started 90 min ago (in the previous hour): only the current 15-min partial hour is added
    e.mgr.set_live(state="ready", url=T.LIVE_URL, started_at=clock.t - 5400.0, until=clock.t + 1800.0)
    sp = e.mgr.spend(fresh=True)
    expected = round(10.0 + 0.25 * e.mgr.rate(), 2)
    assert sp["used"] == pytest.approx(expected, abs=0.01)


def test_running_session_above_margin_is_not_stopped_early(tmp_path):
    clock = T.Clock()
    e = T.Env(tmp_path, clock=clock, cfg=T.fast_cfg(ready_timeout_s=1e6, spend_check_s=60.0),
              wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
    _ready(e, used=10.0)
    assert e.post("/api/c/start", {"minutes": 5}).status_code == 202
    e.wait_job()
    ended = [a["result"] for a in e.mgr.audit_tail() if a["what"] == "start"][-1]
    assert ended == "ended: auto-stop"


def test_extend_also_checks_duration_budget(tmp_path):
    e = T.Env(tmp_path, cfg=T.fast_cfg())
    _ready(e, used=46.5)      # $3.50 left: enough for 10 min (~$0.35 + $3), not 120 min (~$4.20 + $3)
    t0 = e.clock.t
    e.mgr.set_live(state="ready", url=T.LIVE_URL, started_at=t0, until=t0 + 600)
    with pytest.raises(J.JobError) as exc:
        e.mgr.extend(120, "t")
    assert exc.value.status == 402
    d = e.mgr.extend(10, "t")
    assert d["until"] == t0 + 1200
