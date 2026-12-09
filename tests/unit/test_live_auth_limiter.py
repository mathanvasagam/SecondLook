"""Audit R2 M2: LiveAuth checks the access key first and touches the limiter (a JSON file on the Volume) only for a wrong key; the
file store keeps what it read in memory."""
from types import SimpleNamespace

from fastapi.testclient import TestClient
from test_live_server import KEY, make_system

from secondlook.watch import live_server as L


class SpyLimiter:
    """Locks an address for 30 s after 3 failures; records every call."""

    def __init__(self, clock) -> None:
        self.clock, self.calls, self.fails, self.until = clock, [], {}, {}

    def retry_after(self, who):
        self.calls.append(("retry_after", who))
        return max(0.0, self.until.get(who, 0.0) - self.clock())

    def fail(self, who):
        self.calls.append(("fail", who))
        self.fails[who] = self.fails.get(who, 0) + 1
        if self.fails[who] >= 3:
            self.until[who] = self.clock() + 30.0

    def ok(self, who):
        self.calls.append(("ok", who))

    def tries_left(self, who):
        return max(0, 3 - self.fails.get(who, 0))


def req(key=None, ip="198.51.100.7"):
    return SimpleNamespace(headers={"x-lv-key": key} if key is not None else {}, cookies={}, client=SimpleNamespace(host=ip))


def test_the_right_key_never_touches_the_limiter():
    t = [1000.0]
    lim = SpyLimiter(lambda: t[0])
    a = L.LiveAuth(KEY, clock=lambda: t[0], limiter=lim)
    for _ in range(50):
        assert a.ok(req(KEY))
    assert lim.calls == []


def test_a_lock_refuses_the_right_key_until_it_ends():
    t = [1000.0]
    lim = SpyLimiter(lambda: t[0])
    a = L.LiveAuth(KEY, clock=lambda: t[0], limiter=lim)
    for i in range(3):
        assert not a.ok(req(f"wrong-{i}"))
    assert lim.fails == {"198.51.100.7": 3}
    assert not a.ok(req(KEY))      # locked: even the right key, with no store read
    assert a.ok(req(KEY, ip="203.0.113.1"))      # another address is not locked
    n = len(lim.calls)
    assert not a.ok(req("wrong-x"))      # a guess while locked is not counted again
    assert lim.fails == {"198.51.100.7": 3} and len(lim.calls) > n
    t[0] += 31
    assert a.ok(req(KEY))


def test_the_file_store_reads_the_volume_once(tmp_path):
    p = tmp_path / "live_auth_store.json"
    p.write_text('{"a": 1}')
    s = L._JsonFileStore(p)
    assert s.get_json("a") == 1
    p.write_text('{"a": 2}')      # the file is not read again
    assert s.get_json("a") == 1
    s.put_json("b", 3)
    assert s.get_json("b") == 3 and L._JsonFileStore(p).get_json("b") == 3 and L._JsonFileStore(p).get_json("a") == 1


def test_proxied_requests_with_the_key_pass_through_the_guard():
    app = L.create_live_app(make_system(), KEY)
    lim = SpyLimiter(lambda: 0.0)
    app.state.auth.limiter = lim
    with TestClient(app) as c:
        for _ in range(5):
            assert c.get("/api/state", headers={"X-LV-Key": KEY}).status_code == 200
        assert lim.calls == []
        assert c.get("/api/state", headers={"X-LV-Key": "wrong"}).status_code == 401
        assert ("fail", "testclient") in lim.calls
