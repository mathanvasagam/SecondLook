"""4 Dec 2026: alert channels are set up in the app (Settings, Connect your apps): the control service keeps them (encrypted), writes
the account's Secret lv-notify (every Start attaches it) and passes them to a running lv-live, which applies them at once. A phone
call channel reads the alert aloud (Twilio, the SMS account)."""
import pathlib

import httpx
import pytest

from secondlook.control import jobs as J
from secondlook.watch import notify as NT

UI = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "control" / "static" / "ui"


class Store:
    def __init__(self):
        self.s = {}

    def get_secret(self, n):
        return self.s.get(n)

    def put_secret(self, n, v):
        self.s[n] = v


class Runner:
    def __init__(self):
        self.calls = []

    def create_secrets(self, env, secrets, log):
        self.calls.append(secrets)


def mgr(state="stopped"):
    m = J.Manager.__new__(J.Manager)
    m.store, m.runner, m.live_key, m.environ, m.control_url = Store(), Runner(), "k", {}, None
    m.account_env = lambda: {"MODAL_TOKEN_ID": "x"}
    m.audit = lambda *a: None
    m.log = lambda *a: None
    m.live_state = lambda: {"state": state, "url": "https://live.example"}
    return m


def test_channels_are_saved_merged_and_written_as_the_secret():
    m = mgr()
    r = m.set_notify_channels({"LV_DISCORD_WEBHOOK": " https://discord.com/api/webhooks/1/abc "}, "owner")
    assert r["configured"]["discord"] and r["live"] is None and r["filled"] == ["LV_DISCORD_WEBHOOK"]
    assert m.runner.calls[-1] == {"lv-notify": {"LV_DISCORD_WEBHOOK": "https://discord.com/api/webhooks/1/abc"}}
    r = m.set_notify_channels({"LV_TWILIO_SID": "AC1", "LV_TWILIO_TOKEN": "t", "LV_TWILIO_FROM": "+1", "LV_TWILIO_TO": "+91"}, "owner")
    assert r["configured"]["discord"] and r["configured"]["call"] and r["configured"]["sms"]
    r = m.set_notify_channels({"LV_DISCORD_WEBHOOK": ""}, "owner")      # disconnect
    assert not r["configured"]["discord"] and "LV_DISCORD_WEBHOOK" not in m.runner.calls[-1]["lv-notify"]
    assert m._live_deploy_env()["LV_NOTIFY_SECRET"] == "1"      # every Start attaches the Secret
    with pytest.raises(J.JobError):
        m.set_notify_channels({"PATH": "/x"}, "owner")      # only channel settings


def test_a_running_service_gets_them_at_once(monkeypatch):
    m = mgr("ready")
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(url=url, key=headers["X-LV-Key"], values=json["values"])
        return httpx.Response(200, json={"configured": {"discord": True}})
    monkeypatch.setattr(httpx, "post", post)
    r = m.set_notify_channels({"LV_DISCORD_WEBHOOK": "https://discord.com/api/webhooks/1/abc"}, "owner")
    assert r["live"] == {"discord": True} and sent["url"].endswith("/api/channel_env") and sent["key"] == "k"
    assert sent["values"]["LV_DISCORD_WEBHOOK"].startswith("https://") and sent["values"]["LV_TWILIO_SID"] == ""


def test_apply_env_sets_and_clears_only_channel_keys():
    env = {"LV_TWILIO_SID": "old"}
    assert sorted(NT.apply_env({"LV_TWILIO_SID": "", "LV_DISCORD_WEBHOOK": "u", "PATH": "x"}, env)) == ["LV_DISCORD_WEBHOOK", "LV_TWILIO_SID"]
    assert env == {"LV_DISCORD_WEBHOOK": "u"}


def test_call_channel_reads_the_alert():
    seen = []
    client = httpx.Client(transport=httpx.MockTransport(lambda req: seen.append(req) or httpx.Response(201, json={})))
    env = {"LV_TWILIO_SID": "AC1", "LV_TWILIO_TOKEN": "t", "LV_TWILIO_FROM": "+1555", "LV_TWILIO_TO": "+911, +912"}
    NT.send_call(NT.Message(kind="alert", title="Someone fell (P1)", body="Camera 1 at 10:02 <b>"), env, client)
    assert [r.url.path for r in seen] == ["/2010-04-01/Accounts/AC1/Calls.json"] * 2
    body = seen[0].content.decode()
    assert "Twiml=%3CResponse%3E%3CSay" in body and "Someone+fell" in body and "%3Cb%3E" not in body      # escaped
    assert NT.configured(env)["call"] and "call" in NT.DEFAULTS["level2"]


def test_settings_has_connect_your_apps():
    s = (UI / "views" / "settings.js").read_text()
    assert 'section("Connect your apps", connectApps(ctx))' in s and 'api.ctl("notify/channels", { values })' in s
    for ch in ("discord", "twilio", "telegram", "slack", "ntfy", "email", "webhook"):
        assert f'id: "{ch}"' in s


def test_alert_names_the_camera_and_the_call_reads_no_link():
    import tempfile
    nt = NT.Notifier(pathlib.Path(tempfile.mkdtemp()), b"k" * 32)
    try:
        msg = nt.alert_message("a" * 32, {"label": "door", "camera": "Kitchen", "wall": "2026-12-04T10:00:00+00:00",
                                          "level": "urgent"}, escalation=False)
        assert "Camera: Kitchen" in msg.body
        msg = NT.Message("alert", "SecondLook alert: door", "Rule: door\nCamera: Kitchen\nAcknowledge: https://x.example/ack/1", 5)
        said = NT.call_twiml(msg)
        assert "Camera: Kitchen" in said and "://" not in said and "Acknowledge" not in said
    finally:
        nt.stop()
