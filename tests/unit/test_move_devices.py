"""A move to another Modal account, invisible to every device (control/move.py): two real control apps in-process, the OLD one
reaching the NEW one through a TestClient (its public API, as over the network)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from test_control_t225 import HF_TOKEN, LIVE_KEY, TOKEN_ID, Env, ready_env

from secondlook.control import move as MV
from secondlook.control import store as ST

OLD = "https://old-ws--lv-control-serve.us-east.modal.run"
NEW = f"https://ws-{TOKEN_ID[-4:].lower()}--lv-control-serve.us-east.modal.run"      # the connected account's workspace (FakeRunner)


def two_apps(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    old, new = Env(tmp_path / "old"), Env(tmp_path / "new")
    old.c = TestClient(old.app, base_url=OLD)      # Host = the old address: the app knows its own origin from it
    reached: list[str] = []

    def remote(url):
        reached.append(url)
        return MV.RemoteApp(url, http=TestClient(new.app, base_url=NEW))
    old.mgr.remote_app = remote
    return old, new, reached





def test_an_app_that_has_not_moved_says_so(tmp_path):
    old, _new, reached = two_apps(tmp_path)
    ready_env(old)
    assert old.get("/api/c/status").json()["moved_to"] is None
    assert old.c.get("/api/c/moved").json() == {"to": None}
    assert old.post("/api/c/forward").status_code == 409
    old.mgr.set_setup(control_url=OLD + "/", state="done")      # a Setup on its own account: still not moved
    assert old.get("/api/c/status").json()["moved_to"] is None and not reached


def test_a_signed_in_device_lands_on_the_new_app_signed_in_with_the_settings_carried(tmp_path):
    old, new, reached = two_apps(tmp_path)
    ready_env(old)                                          # account, Hugging Face token and a budget set in Settings
    old.post("/api/c/idle", {"minutes": 30})
    old.mgr.set_setup(control_url=NEW, state="done")       # what Setup on the new account records
    assert old.get("/api/c/status").json()["moved_to"] == NEW
    assert TestClient(old.app, base_url=OLD).get("/api/c/moved").json() == {"to": NEW}      # signed out too: where to go
    r = old.post("/api/c/forward")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["state"] == "ready" and j["open"].startswith(NEW + "/ui/#pair=") and reached == [NEW]
    # the new app has the settings: nothing to enter again there
    assert new.store.account()["token_id"] == TOKEN_ID and new.store.get_secret(ST.HF) == HF_TOKEN
    assert new.mgr.budget()["usd"] == 50 and new.mgr.idle_minutes() == 30
    # the device claims the one-time code on the new app: signed in there
    phone = TestClient(new.app, base_url=NEW)
    code = j["open"].split("#pair=")[1]
    assert phone.post("/api/c/pair/claim", json={"code": code}).status_code == 200
    assert phone.get("/api/c/me").status_code == 200
    assert phone.post("/api/c/pair/claim", json={"code": code}).status_code == 401      # works once
    # a second device: a new code; the settings are not sent again
    carried_before = sum("settings carried" in str(a) for a in old.store.get_json("audit", []) or [])
    j2 = old.post("/api/c/forward").json()
    assert j2["open"] != j["open"]
    assert sum("settings carried" in str(a) for a in old.store.get_json("audit", []) or []) == carried_before
    assert old.store.get_json("move")["carried"] == ["Modal account", "Hugging Face token", "budget", "idle sleep"]
    # the old app's own sessions there end each time: only the devices' sessions are left on the new app
    assert len(new.app.state.sessions.listing(None)) == 1      # one phone signed in; none of the old app's own sessions


def test_a_new_app_that_already_has_an_account_keeps_it_and_its_setup(tmp_path):
    old, new, _ = two_apps(tmp_path)
    ready_env(old)
    old.mgr.set_setup(control_url=NEW, state="done")
    new.login()
    assert new.post("/api/c/account", {"token_id": "ak-OTHER00000001", "token_secret": "as-good0000000000"}).status_code == 200
    new.mgr.set_setup(state="done", control_url=NEW)
    assert old.post("/api/c/forward").json()["state"] == "ready"
    assert new.store.account()["token_id"] == "ak-OTHER00000001" and new.mgr.setup_state()["state"] == "done"
    assert "Modal account" not in old.store.get_json("move")["carried"]


def test_reconnecting_another_account_ends_the_move(tmp_path):
    old, _new, _ = two_apps(tmp_path)
    ready_env(old)
    old.mgr.set_setup(control_url=NEW, state="done")
    assert old.get("/api/c/status").json()["moved_to"] == NEW
    old.post("/api/c/account", {"token_id": "ak-OTHER00000001", "token_secret": "as-good0000000000"})
    old.mgr.set_setup(control_url=NEW, state="done")      # even with the old record: the address is not this account's workspace
    assert old.get("/api/c/status").json()["moved_to"] is None
    assert old.post("/api/c/forward").status_code == 409


def test_a_move_back_is_not_a_loop_for_any_device(tmp_path):
    old, new, _ = two_apps(tmp_path)
    ready_env(old)
    old.mgr.set_setup(control_url=NEW, state="done")
    new.mgr.moved_to = lambda own_origin, setup=None, mv=None: OLD      # the new app moved back to the old one
    assert old.post("/api/c/forward").json() == {"state": "home"}
    assert old.get("/api/c/status").json()["moved_to"] is None                     # home again: signed-in devices stay
    assert TestClient(old.app, base_url=OLD).get("/api/c/moved").json() == {"to": None}      # and signed-out ones too


def test_a_setup_into_a_named_environment_is_a_move_too(tmp_path):
    old, _new, _ = two_apps(tmp_path)
    ready_env(old)
    env_url = f"https://ws-{TOKEN_ID[-4:].lower()}-staging--lv-control-serve.us-east.modal.run"
    old.mgr.set_setup(control_url=env_url, state="done")
    assert old.get("/api/c/status").json()["moved_to"] == env_url
    old.mgr.set_setup(control_url="https://someone-else--lv-control-serve.us-east.modal.run", state="done")
    assert old.get("/api/c/status").json()["moved_to"] is None


def test_an_older_new_app_is_updated_first_and_the_device_waits(tmp_path, monkeypatch):
    old, _new, _reached = two_apps(tmp_path)
    ready_env(old)
    old.mgr.set_setup(control_url=NEW, state="done")
    monkeypatch.setattr(MV.RemoteApp, "features", lambda self: [])      # a new app deployed before this change
    r = old.post("/api/c/forward")
    assert r.status_code == 202 and r.json()["state"] == "updating"
    old.wait_job()
    assert len(old.runner.control_envs) == 1 and old.runner.control_envs[-1]["MODAL_TOKEN_ID"] == TOKEN_ID      # redeployed there
    assert old.post("/api/c/forward").json()["state"] == "updating"      # still old: the device waits, no second deploy yet
    old.wait_job()
    assert len(old.runner.control_envs) == 1
    monkeypatch.setattr(MV.RemoteApp, "features", lambda self: None)     # down / cold: never a reason to redeploy
    assert old.post("/api/c/forward").status_code == 502 and len(old.runner.control_envs) == 1


def test_a_new_app_that_refuses_the_key_is_said(tmp_path):
    old, new, _ = two_apps(tmp_path)
    ready_env(old)
    old.mgr.set_setup(control_url=NEW, state="done")
    new.mgr.live_key = "another-key"
    new.app = None
    old.mgr.remote_app = lambda url: MV.RemoteApp(url, http=TestClient(
        __import__("secondlook.control.server", fromlist=["x"]).create_control_app(new.mgr, "another-key-" + "z" * 30, new.cfg,
                                                                                 clock=new.clock), base_url=NEW))
    r = old.post("/api/c/forward")
    assert r.status_code == 502 and "did not accept the access key" in r.json()["detail"]


def test_the_target_is_only_ever_setups_https_address():
    assert MV.origin_of("https://a--lv-control-serve.modal.run/ui/#pair=x") == "https://a--lv-control-serve.modal.run"
    for bad in ("http://a.modal.run", "javascript:alert(1)", "https://user:pw@a.modal.run", "", None, "a.modal.run"):
        assert MV.origin_of(bad) is None, bad
    with pytest.raises(MV.MoveError):
        MV.RemoteApp("http://evil.example")


def test_healthz_announces_the_forward_feature(tmp_path):
    e = Env(tmp_path)
    assert e.c.get("/healthz").json() == {"ok": True, "features": ["forward"]}
    assert LIVE_KEY not in e.c.get("/api/c/moved").text
