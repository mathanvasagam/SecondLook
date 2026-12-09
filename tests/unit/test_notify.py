"""Product upgrade item 4: the notifier (watch/notify.py) and its live server routes. No network: httpx runs on a MockTransport and SMTP
is a stand-in class."""
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from secondlook.watch import live_server as L
from secondlook.watch import notify as NT
from secondlook.watch.build import FanoutHub
from secondlook.watch.ingest import PushSource
from secondlook.watch.loop import FrameBuffer

SECRET = "s3cret-value-never-shown"
ENV = {"LV_NTFY_URL": "https://ntfy.example", "LV_NTFY_TOPIC": "topic-" + SECRET, "LV_NTFY_TOKEN": "tk-" + SECRET,
       "LV_TELEGRAM_TOKEN": "tg-" + SECRET, "LV_TELEGRAM_CHAT": "42", "LV_SLACK_WEBHOOK": "https://hooks.slack.example/" + SECRET,
       "LV_DISCORD_WEBHOOK": "https://discord.example/api/webhooks/" + SECRET, "LV_WEBHOOK_URL": "https://hook.example/" + SECRET,
       "LV_SMTP_HOST": "smtp.example", "LV_SMTP_FROM": "lv@example.org", "LV_SMTP_TO": "a@example.org, b@example.org",
       "LV_SMTP_USER": "u", "LV_SMTP_PASS": "pw-" + SECRET,
       "LV_TWILIO_SID": "AC1", "LV_TWILIO_TOKEN": "tw-" + SECRET, "LV_TWILIO_FROM": "+100", "LV_TWILIO_TO": "+200",
       "LV_PUBLIC_URL": "https://lv.example"}
KEY = b"k" * 32


class Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def recorder(status: int = 200):
    calls: list[httpx.Request] = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return httpx.Response(status, json={"ok": True})
    return calls, httpx.Client(transport=httpx.MockTransport(handle))


def msg(**kw) -> NT.Message:
    base = {"kind": "alert", "title": "SecondLook alert: fall", "body": "Rule: fall", "priority": 5, "aid": "s1-a1",
                "ack_url": "https://lv.example/ack/tok", "click": "https://lv.example/dash"}
    return NT.Message(**{**base, **kw})


# ------------------------------------------------------------------------------------------------ channels
def test_configured_needs_every_required_var():
    assert NT.configured({}) == {c: False for c in NT.CHANNELS}
    got = NT.configured(ENV)
    assert all(got.values())
    assert NT.configured({"LV_NTFY_TOPIC": "t"})["ntfy"] is True       # a public topic needs no access token
    assert NT.configured({"LV_SLACK_WEBHOOK": "  "})["slack"] is False


def test_ntfy_request():
    calls, client = recorder()
    NT.send_ntfy(msg(), ENV, client)
    r = calls[0]
    assert r.method == "POST" and str(r.url) == f"https://ntfy.example/topic-{SECRET}"
    assert r.headers["Authorization"] == f"Bearer tk-{SECRET}" and r.headers["Priority"] == "5" and r.headers["Title"] == "SecondLook alert: fall"
    assert r.headers["Click"] == "https://lv.example/dash" and r.headers["Tags"] == "rotating_light"
    assert r.headers["Actions"] == "http, Acknowledge, https://lv.example/ack/tok, method=POST, clear=true"
    assert r.content == b"Rule: fall"


def test_telegram_slack_discord_webhook_sms_requests():
    calls, client = recorder()
    NT.send_telegram(msg(), ENV, client)
    NT.send_slack(msg(), ENV, client)
    NT.send_discord(msg(), ENV, client)
    NT.send_webhook(msg(), ENV, client)
    NT.send_sms(msg(), ENV, client)
    tg, sl, dc, wh, sms = calls
    assert str(tg.url) == f"https://api.telegram.org/bottg-{SECRET}/sendMessage"
    body = json.loads(tg.content)
    assert body["chat_id"] == "42" and "Rule: fall" in body["text"] and body["disable_web_page_preview"] is True
    assert json.loads(sl.content)["unfurl_links"] is False and str(sl.url) == ENV["LV_SLACK_WEBHOOK"]
    assert json.loads(dc.content)["allowed_mentions"] == {"parse": []}
    w = json.loads(wh.content)
    assert w["aid"] == "s1-a1" and w["ack_url"] == "https://lv.example/ack/tok" and "image_jpeg_b64" not in w
    assert str(sms.url) == "https://api.twilio.com/2010-04-01/Accounts/AC1/Messages.json"
    assert sms.headers["Authorization"].startswith("Basic ") and b"To=%2B200" in sms.content


def test_image_only_when_given():
    calls, client = recorder()
    NT.send_ntfy(msg(image=b"\xff\xd8jpeg"), ENV, client)
    NT.send_telegram(msg(image=b"\xff\xd8jpeg"), ENV, client)
    assert calls[0].method == "PUT" and calls[0].content == b"\xff\xd8jpeg" and calls[0].headers["Filename"] == "alert.jpg"
    assert str(calls[1].url).endswith("/sendPhoto")


def test_email_uses_starttls_and_login(monkeypatch):
    seen = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            seen["addr"] = (host, port, timeout)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self, context):
            seen["tls"] = True

        def login(self, u, p):
            seen["login"] = u

        def send_message(self, m):
            seen["to"], seen["subject"] = m["To"], m["Subject"]
    monkeypatch.setattr(NT.smtplib, "SMTP", FakeSMTP)
    NT.send_email(msg(), ENV)
    assert seen == {"addr": ("smtp.example", 587, NT.SEND_TIMEOUT_S), "tls": True, "login": "u",
                    "to": "a@example.org, b@example.org", "subject": "SecondLook alert: fall"}


def test_retry_is_bounded_and_errors_hold_no_secret():
    n = {"calls": 0}

    def handle(req):
        n["calls"] += 1
        if n["calls"] == 1:
            raise httpx.ConnectError(f"cannot reach {req.url}")
        return httpx.Response(503)
    client = httpx.Client(transport=httpx.MockTransport(handle))
    slept = []
    err = NT.send_with_retry("telegram", msg(), ENV, client, sleep=slept.append)
    assert n["calls"] == NT.SEND_TRIES and len(slept) == NT.SEND_TRIES - 1
    assert err == "HTTP 503" and SECRET not in err
    calls, client = recorder(401)
    assert NT.send_with_retry("slack", msg(), ENV, client, sleep=slept.append) == "HTTP 401" and len(calls) == 1      # not retried
    n["calls"] = 0

    def boom(req):
        raise httpx.ConnectError(f"cannot reach {req.url}")
    err = NT.send_with_retry("telegram", msg(), ENV, httpx.Client(transport=httpx.MockTransport(boom)), sleep=lambda s: None)
    assert err == "ConnectError" and SECRET not in err


# ------------------------------------------------------------------------------------------------ tokens
def test_ack_token_expires_and_is_single_use(tmp_path):
    clock = Clock()
    db = NT.NotifyDB(tmp_path / "n.sqlite")
    tok = NT.AckTokens(KEY, db, ttl_s=60, clock=clock)
    t = tok.make("s1-a1")
    assert tok.check(t) == ("s1-a1", "ok") and tok.check(t) == ("s1-a1", "ok")      # checking does not spend it
    assert tok.consume(t) == ("s1-a1", "ok")
    assert tok.consume(t) == (None, "used") and tok.check(t) == (None, "used")
    assert NT.AckTokens(KEY, NT.NotifyDB(tmp_path / "n.sqlite"), clock=clock).consume(t) == (None, "used")      # persisted
    t2 = tok.make("s1-a2")
    clock.t += 61
    assert tok.consume(t2) == (None, "expired")
    t3 = tok.make("s1-a3")
    assert NT.AckTokens(b"other" * 8, db, clock=clock).check(t3) == (None, "bad")
    forged = t3.replace("s1-a3", "s1-a4")
    assert tok.check(forged) == (None, "bad") and tok.check("") == (None, "bad") and tok.check("x" * 400) == (None, "bad")


# ------------------------------------------------------------------------------------------------ settings
def test_settings_validation_and_atomic_write(tmp_path):
    st = NT.SettingsStore(tmp_path / NT.SETTINGS_FILE)
    assert st.get() == NT.DEFAULTS
    with pytest.raises(NT.SettingsError):
        st.set({"level1": ["pigeon"]})
    with pytest.raises(NT.SettingsError):
        st.set({"escalate_after_s": 1})
    with pytest.raises(NT.SettingsError):
        st.set({"include_image": "yes"})
    with pytest.raises(NT.SettingsError):
        st.set({"token": "x"})
    with pytest.raises(NT.SettingsError):
        st.set({"quiet_rules": ["x" * 200]})
    got = st.set({"level1": ["ntfy", "ntfy"], "level2": ["sms"], "escalate_after_s": 30, "quiet_rules": [" waving "]})
    assert got["level1"] == ["ntfy"] and got["escalate_after_s"] == 30 and got["quiet_rules"] == ["waving"]
    assert NT.SettingsStore(tmp_path / NT.SETTINGS_FILE).get() == got
    assert not (tmp_path / "notify_settings.tmp").exists()
    (tmp_path / NT.SETTINGS_FILE).write_text("{broken")
    assert NT.SettingsStore(tmp_path / NT.SETTINGS_FILE).get() == NT.DEFAULTS


# ------------------------------------------------------------------------------------------------ the notifier
def make_notifier(tmp_path, clock, env=ENV, status=200):
    calls, client = recorder(status)
    n = NT.Notifier(tmp_path, KEY, env=env, client=client, clock=clock, sleep=lambda s: None)
    n.settings.set({"level1": ["ntfy"], "level2": ["sms"], "escalate_after_s": 30})
    return n, calls


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        time.sleep(0.01)
    return cond()


ALERT = {"type": "alert", "id": "s1-a1", "label": "fall", "person": "P1", "wall": "2027-01-15T08:00:00+00:00",
         "confirm": {"p": 0.93}, "question": "Did someone fall?"}


def test_alert_goes_to_every_chosen_app_at_once_and_asks_for_no_acknowledgement(tmp_path, capsys):
    """5 Dec 2026: no acknowledgement is waited for: the level 1 app and an Urgent alert's level 2 text get it at once, the message has
    no acknowledge link, and nothing is left to escalate later."""
    clock = Clock(1_800_000_000.0)
    n, calls = make_notifier(tmp_path, clock)      # level1 ntfy, level2 sms
    n.image_fn = lambda aid: b"\xff\xd8never"
    n.handle(dict(ALERT))
    assert wait_for(lambda: len(calls) == 2)
    ntfy = next(r for r in calls if "ntfy.example" in str(r.url))
    body = ntfy.content.decode()
    assert ntfy.headers["Title"] == "URGENT: fall" and "Who: P1" in body and "How sure: very sure (93%)" in body and "When: 08:00 UTC" in body
    assert "/ack/" not in body and "Acknowledge" not in body and "Actions" not in ntfy.headers and b"never" not in ntfy.content
    assert any("api.twilio.com" in str(r.url) for r in calls)
    assert n.db.get("s1-a1")["state"] == "escalated"
    clock.t += 1000
    assert n.escalate_due() == 0
    n.stop()
    out = capsys.readouterr().out
    assert SECRET not in out and "sent via ntfy" in out


def test_a_pending_row_of_an_older_version_still_escalates_once(tmp_path):
    clock = Clock()
    db = NT.NotifyDB(tmp_path / NT.DB_FILE)
    db.add("s1-a1", "fall", clock.t, "pending", {"label": "fall"}, clock.t)
    n, calls = make_notifier(tmp_path, clock)
    assert n.escalate_due() == 1 and wait_for(lambda: len(calls) == 1) and b"Still+going+on%3A+fall" in calls[0].content
    assert n.escalate_due() == 0
    n.stop()


def test_quiet_rules_unconfigured_and_queue_never_blocks(tmp_path):
    clock = Clock()
    n, _calls = make_notifier(tmp_path, clock)
    n.settings.set({"quiet_rules": ["fall"]})
    n.handle(dict(ALERT))
    assert n.db.get("s1-a1") is None
    n.stop()
    bare = NT.Notifier(tmp_path / "b", KEY, env={}, clock=clock)
    assert not bare.enabled
    bare.handle(dict(ALERT))
    assert bare.db.get("s1-a1") is None      # no channel: nothing kept, nothing sent
    for _ in range(NT.QUEUE_MAX + 5):      # the push thread is not started: the queue fills, then events are dropped, never waited on
        bare.on_event(dict(ALERT))
    assert bare.dropped == 5
    bare.on_event({"type": "state"})      # other events are ignored
    bare.stop()


def test_health_events_respect_state_cooldown_and_switch(tmp_path):
    clock = Clock()
    n, calls = make_notifier(tmp_path, clock)
    n.handle({"type": "camera_health", "state": "ok"})
    n.handle({"type": "camera_health", "state": "dark", "detail": "the picture is dark"})
    n.handle({"type": "camera_health", "state": "dark"})
    assert wait_for(lambda: len(calls) == 1)
    assert calls[0].headers["Priority"] == "4" and b"dark" in calls[0].content
    clock.t += NT.HEALTH_COOLDOWN_S + 1
    n.settings.set({"notify_health": False})
    n.handle({"type": "service_health", "state": "down"})
    time.sleep(0.05)
    assert len(calls) == 1
    n.settings.set({"notify_health": True})
    n.handle({"type": "service_health", "state": "down"})
    assert wait_for(lambda: len(calls) == 2)
    n.stop()


def test_view_and_test_send_hold_no_secret(tmp_path, capsys):
    clock = Clock()
    n, _calls = make_notifier(tmp_path, clock, status=403)
    n.settings.set({"level1": ["ntfy", "slack"]})
    v = n.view()
    assert v["configured"]["ntfy"] is True and v["public_base"] is True
    res = n.test()
    assert res["ntfy"] == {"ok": False, "error": "HTTP 403"} and res["slack"]["error"] == "HTTP 403"
    text = json.dumps(v) + json.dumps(res) + capsys.readouterr().out + (tmp_path / NT.SETTINGS_FILE).read_text()
    assert SECRET not in text
    n.stop()


def test_public_base_rules():
    assert NT.public_base_from_env({"LV_PUBLIC_URL": "https://a.example/"}) == "https://a.example"
    assert NT.public_base_from_env({"LV_PUBLIC_URL": "http://a.example"}) == ""
    assert NT.public_base_from_env({"LV_PUBLIC_URL": "https://a.example/x?y"}) == ""
    assert NT.base_from_host("lv--live.modal.run") == "https://lv--live.modal.run"
    assert NT.base_from_host("localhost:8000") == "http://localhost:8000"
    assert NT.base_from_host("evil.example/path") == ""


# ------------------------------------------------------------------------------------------------ routes
class FakeLoop:
    def __init__(self) -> None:
        from secondlook.watch.loop import WatchCfg
        self.items, self.tracks, self.focus, self.memory, self.cfg = [], None, None, None, WatchCfg()

    def state(self) -> dict:
        return {"t": 1.0, "watch": [], "windows": []}

    def submit(self, text: str) -> None:
        pass


@pytest.fixture
def live_app(tmp_path, monkeypatch):
    for k in list(ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LV_SLACK_WEBHOOK", "https://hooks.slack.example/" + SECRET)
    monkeypatch.setenv("LV_PUBLIC_URL", "https://lv.example")
    system = SimpleNamespace(loop=FakeLoop(), hub=FanoutHub(None), buffer=FrameBuffer(), ingest=SimpleNamespace(src=PushSource()), people=None)
    hist = SimpleNamespace(root=str(tmp_path), commit=lambda: None, recent=lambda *a, **k: [], events_since=lambda *a, **k: [],
                           alert=lambda aid: None)
    app = L.create_live_app(system, "sesame", history=hist)
    calls, client = recorder()
    app.state.live.notifier.client = client
    app.state.live.notifier.settings.set({"level1": ["slack"], "level2": []})
    with TestClient(app) as c:
        yield c, app, system, calls


def test_notify_routes_need_a_session_and_hold_no_secret(live_app):
    c, _app, _system, calls = live_app
    assert c.get("/api/notify/settings").status_code == 401
    h = {"X-LV-Key": "sesame"}
    v = c.get("/api/notify/settings", headers=h).json()
    assert v["configured"]["slack"] is True and v["configured"]["ntfy"] is False and SECRET not in json.dumps(v)
    r = c.post("/api/notify/settings", headers=h, json={"escalate_after_s": 5})
    assert r.status_code == 400 and "escalate_after_s" in r.json()["detail"]
    r = c.post("/api/notify/settings", headers=h, json={"escalate_after_s": 60, "include_image": True})
    assert r.status_code == 200 and r.json()["settings"]["escalate_after_s"] == 60
    r = c.post("/api/notify/test", headers=h)
    assert r.json() == {"results": {"slack": {"ok": True, "error": None}}} and len(calls) == 1


def test_ack_link_acknowledges_once_through_the_ack_path(live_app):
    c, app, system, calls = live_app
    got = []
    system.hub.subscribe(got.append)
    nt = app.state.live.notifier
    system.hub({"type": "alert", "label": "fall", "t": 1.0, "p_yes": 0.9})      # no id from the loop: Live gives one, the notifier takes it
    assert wait_for(lambda: len(calls) == 1)
    aid = next(iter(app.state.live.alerts))
    assert nt.db.get(aid) is not None
    path = NT.ACK_PATH + nt.tokens.make(aid)      # alerts carry no link now (5 Dec 2026); a link sent before still works
    page = c.get(path)      # no session: the token is the credential; GET only shows the button
    assert page.status_code == 200 and "Acknowledge this alert?" in page.text and aid not in app.state.live.acked_ids
    r = c.post(path)
    assert r.status_code == 200 and "Acknowledged" in r.text and aid in app.state.live.acked_ids
    assert any(e.get("type") == "alert_ack" and e.get("id") == aid for e in got)
    assert wait_for(lambda: nt.db.get(aid)["state"] == "acked")
    assert c.post(path).status_code == 410 and c.get(path).status_code == 410
    assert c.get("/ack/v1.x.1.n.bad").status_code == 403


def test_ack_link_is_rate_limited(live_app):
    c, *_ = live_app
    codes = [c.get(f"/ack/v1.x.1.n.bad{i}").status_code for i in range(L.ACK_LIMIT[0] + 1)]
    assert codes[:L.ACK_LIMIT[0]] == [403] * L.ACK_LIMIT[0] and codes[-1] == 429


def test_no_history_root_means_no_notifier():
    system = SimpleNamespace(loop=FakeLoop(), hub=FanoutHub(None), buffer=FrameBuffer(), ingest=SimpleNamespace(src=PushSource()), people=None)
    app = L.create_live_app(system, "sesame")
    assert app.state.live.notifier is None
    with TestClient(app) as c:
        assert c.get("/api/notify/settings", headers={"X-LV-Key": "sesame"}).status_code == 503
        assert c.get("/ack/v1.x.1.n.m").status_code == 404


def test_test_send_reaches_the_level2_text_and_call_too(tmp_path):
    """Send a test must check a text or call kept for "if nobody answers", not only the "at once" list."""
    n, calls = make_notifier(tmp_path, Clock())            # level1 ntfy, level2 sms
    res = n.test()
    assert res["ntfy"]["ok"] and res["sms"]["ok"]
    assert len(calls) == 2
    n.stop()


def test_ntfy_without_token_sends_no_authorization():
    seen = []
    client = httpx.Client(transport=httpx.MockTransport(lambda req: seen.append(req) or httpx.Response(200, json={})))
    NT.send_ntfy(NT.Message("test", "T", "B", 3), {"LV_NTFY_TOPIC": " Safe_topic "}, client)
    assert str(seen[0].url) == "https://ntfy.sh/Safe_topic" and "authorization" not in seen[0].headers


def test_a_named_person_is_named_in_the_alert(tmp_path):
    """5 Dec 2026: the name given in Settings, People goes with the P-label: "Ashok (P1)"."""
    n, calls = make_notifier(tmp_path, Clock())
    n.settings.set({"level2": []})
    n.handle({**ALERT, "label": "person drinking water (P1)", "person_name": "Ashok"})
    assert wait_for(lambda: len(calls) == 1)
    body = calls[0].content.decode()
    assert "Who: Ashok (P1)" in body
    assert calls[0].headers["Title"] == "URGENT: person drinking water (Ashok, P1)"
    n.stop()


def test_the_live_server_names_the_alerts_person(live_app):
    _c, app, system, calls = live_app
    app.state.live.faces = SimpleNamespace(aliases=lambda: {"Ashok": {"label": "P1"}, "Ravi": {"label": None}})
    system.hub({"type": "alert", "label": "person drinking water (P1)", "person": "P1", "t": 1.0, "p_yes": 0.9})
    assert wait_for(lambda: len(calls) == 1)
    assert "Ashok (P1)" in calls[0].content.decode()


def test_messages_are_plain_words_in_local_time(tmp_path):
    """5 Dec 2026: a deadline that ran out, a camera that stopped and an alert read as plain sentences with the local clock time."""
    assert NT.clock_text("2026-12-05T03:31:50+00:00", -330) == "9:01 AM" and NT.clock_text("2026-12-05T03:31:50+00:00", None) == "03:31 UTC"
    assert NT.sure_text(0.97) == "very sure (97%)" and NT.sure_text(0.5).startswith("not sure")
    n, calls = make_notifier(tmp_path, Clock())
    n.handle({"type": "routine_missed", "what": "someone drinks water (P1)", "person": "P1", "person_name": "Ashok", "count": 0,
              "min_count": 1, "by": "within 5 s", "deadline": True, "tz_offset_min": -330})
    assert wait_for(lambda: len(calls) == 1)
    body = calls[0].content.decode()
    assert calls[0].headers["Title"] == "Did not happen in time: someone drinks water (Ashok, P1)"
    assert "Who: Ashok (P1)" in body and "Time limit: 5 s, ended" in body and "withi" not in body and ("AM" in body or "PM" in body)
    n.handle({"type": "camera_health", "state": "no_frames", "camera_name": "Kitchen"})
    assert wait_for(lambda: len(calls) == 2)
    assert calls[1].headers["Title"] == "Camera problem: Kitchen" and "Kitchen stopped sending video" in calls[1].content.decode()
    n.stop()
