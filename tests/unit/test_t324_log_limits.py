"""T324: client-log redaction of short tokens, Bearer/Basic credentials and quoted keys (F10 C7); the client-log rate counted per session
as well as per device id (F29 C4a); the sign-in and pair-claim bodies capped before pydantic runs (F29 C4b). The F31 reproducers B6, B7
and B10 (`logs/audit_verify/F31/test_f31_repro.py`) are ported here as `test_b6_*`, `test_b7_*` and `test_b10_*`."""
import json
import re
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from test_control_t225 import LIVE_KEY, Env

from secondlook.control import clientlog as CL
from secondlook.control import server as S
from secondlook.control.server import create_control_app

T0 = datetime(2026, 11, 28, 12, 0, tzinfo=UTC).timestamp()
JSON_HDR = {"content-type": "application/json"}


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def upload(device: str, entries=None) -> bytes:
    return json.dumps({"device": device, "page": "cam", "tab": "ab12", "entries": entries or [{"k": "state"}]}).encode()


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


@pytest.fixture
def cenv(tmp_path):
    e = Env(tmp_path)
    e.logs = CL.LogStore(tmp_path / "clientlogs", "control", clock=e.clock)
    e.app = create_control_app(e.mgr, LIVE_KEY, e.cfg, clock=e.clock, logs=e.logs)
    e.c = TestClient(e.app, base_url="https://testserver")
    return e


# ------------------------------------------------------------------ F10 C7: redaction (requirements 1-3)

AK = "ak-" + "Q7" * 8                      # 19 characters, below LONG_B64's 40
BEARER = "sh" + "orttok" + "123abc"


@pytest.mark.parametrize("text,secret", [
    (f"modal said: bad token pair {AK}", AK),
    (f"Authorization: Bearer {BEARER}", BEARER),
    ('{"token": "' + BEARER + '"}', BEARER),
])
def test_b6_clean_str_drops_short_tokens(text, secret):
    assert secret not in CL.clean_str(text), CL.clean_str(text)


@pytest.mark.parametrize("prefix", ("ak-", "as-", "hf_"))
def test_a_13_character_modal_or_hf_token_is_removed_and_the_text_around_it_kept(prefix):
    tok = prefix + "Zq81Lm0Pw3"
    assert len(tok) == 13
    out = CL.clean_str(f"setup failed: {tok} was refused by the server")
    assert tok not in out and "Zq81Lm0Pw3" not in out
    assert out.startswith("setup failed: ") and out.endswith(" was refused by the server")


@pytest.mark.parametrize("scheme", ("Bearer", "Basic", "bearer"))
def test_an_authorization_header_leaves_no_credential_text(scheme):
    cred = "dXNlcjpwYXNz" if scheme == "Basic" else BEARER
    out = CL.clean_str(f"request failed, Authorization: {scheme} {cred} (status 401)")
    assert cred not in out and "(status 401)" in out


@pytest.mark.parametrize("text,gone,kept", [
    ('{"token": "' + BEARER + '", "status": 401}', BEARER, {"status": 401}),
    ('{"session_id":"abc12345","ok":true}', "abc12345", {"ok": True}),
])
def test_a_quoted_key_loses_its_value_and_the_json_stays_readable(text, gone, kept):
    out = CL.clean_str(text)
    assert gone not in out
    parsed = json.loads(out)
    assert all(parsed[k] == v for k, v in kept.items())
    assert "[x]" in parsed.values()
    assert CL.clean_str("{'key': 'v4lue9'}") == "{'key': '[x]'}"


# The `KV_SECRET` of main (before T324): every value it redacted must still be fully redacted (security may only tighten).
MAIN_KV_SECRET = re.compile(r"\b(key|token|cookie|auth\w*|session\w*|pass\w*|code|csrf|secret|sid)\s*[=:]\s*(\S+)", re.IGNORECASE)
MAIN_CASES = (
    # main's own redaction inputs (test_clientlog_t251: URL and key=value tests)
    "GET https://user:pw@lv--x.modal.run/api/x?k=SECRET&b=2#frag failed, then wss://h.run/ws/cam?token=T",
    "failed: password=hunter2 token: abc.def session_id=99 data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ== " + "A" * 50,
    # unquoted values holding a comma, a quote or a brace
    "token=abc,def", 'password=ab"cd', "session=a}b",
    'token="abc"def', "token='ab'c,d", "auth=x'y'z", "csrf=a,b}c]d", "secret=q\"w'e", "sid=a;b)c",
)


@pytest.mark.parametrize("text", MAIN_CASES)
def test_every_value_main_redacted_is_still_fully_redacted(text):
    out = CL.clean_str(text)
    values = [m.group(2) for m in MAIN_KV_SECRET.finditer(CL.strip_url(text))]
    for v in values:
        assert v not in out, out
        for i in range(len(v) - 2):      # no 3-character piece of the value survives
            assert v[i:i + 3] not in out.replace("[x]", " "), (v[i:i + 3], out)


@pytest.mark.parametrize("text,want", [
    ("token=abc,def", "token=[x]"),
    ('password=ab"cd', "password=[x]"),
    ("session=a}b", "session=[x]"),
    ("token: abc.def, ok", "token: [x] ok"),
])
def test_an_unquoted_value_loses_every_non_space_character(text, want):
    assert CL.clean_str(text) == want


@pytest.mark.parametrize("text,gone", [
    ('{"Authorization": "Bearer xyz.abc"}', "xyz"),
    ('{"Authorization": "Bearer ' + BEARER + '"}', BEARER),
    ('{"h": "Bearer ' + BEARER + '", "n": 2}', BEARER),
    ('{"h": "Basic dXNlcjpwYXNz", "n": 2}', "dXNlcjpwYXNz"),
])
def test_a_quoted_authorization_value_keeps_its_closing_quote(text, gone):
    out = CL.clean_str(text)
    assert gone not in out
    json.loads(out)      # the closing quote is kept, so the JSON still parses


@pytest.mark.parametrize("text", ("basic usage of the app", "the basic functionality works", "a bearer of bad news",
                                  "Basic setup done", "bearer: none"))
def test_prose_after_basic_or_bearer_is_not_redacted(text):
    assert CL.clean_str(text) == text


HEADER_CREDS = ("Bearer abc", "Basic abcdefghijkl", "Bearer abcdefgh==x")      # short, all lowercase, `=` inside


@pytest.mark.parametrize("cred", HEADER_CREDS)
@pytest.mark.parametrize("form,want", [
    ("Authorization: {}", "Authorization: [x] [x]"),
    ("proxy-authorization={}; next", "proxy-authorization=[x] [x]; next"),
    ('{{"Authorization": "{}"}}', '{"Authorization": "[x]"}'),
    ("{{'AUTHORIZATION': '{}', 'n': 1}}", "{'AUTHORIZATION': '[x]', 'n': 1}"),
])
def test_any_credential_after_an_authorization_header_is_redacted(cred, form, want):
    out = CL.clean_str(form.format(cred))
    assert out == want      # nothing of the scheme's credential is left, the closing quote and what follows are kept
    assert cred.split()[1] not in out


def test_a_json_and_a_dict_repr_authorization_header_stay_readable():
    for cred in HEADER_CREDS:
        assert json.loads(CL.clean_str(json.dumps({"Authorization": cred}))) == {"Authorization": "[x]"}
        assert CL.clean_str(repr({"Authorization": cred, "n": 1})) == "{'Authorization': '[x]', 'n': 1}"
    assert CL.clean_str("basic usage of the app") == "basic usage of the app"      # outside a header the prose rule holds


def test_the_earlier_free_text_rules_still_hold():
    s = CL.clean_str("failed: password=hunter2 token: abc.def session_id=99 keyboard=1 monkey: 3 " + "A" * 50)
    for bad in ("hunter2", "abc.def", "=99", "A" * 50):
        assert bad not in s
    assert "keyboard=1" in s and "monkey: 3" in s      # a word that only contains `key` is not a secret name


def test_the_log_tail_file_is_clean(tmp_path):
    st = CL.LogStore(tmp_path, "live", clock=Clock())
    path = st.write_tail([
        f"[setup] bad pair {AK} as-Zq81Lm0Pw3 hf_Zq81Lm0Pw3\n",
        f"[http] Authorization: Bearer {BEARER}\n",
        '[http] body {"token": "' + BEARER + '", "n": 1}\n',
        "[live] ready\n",
    ])
    assert path.name.startswith("lv-live.tail-")
    tail = path.read_text()
    for bad in (AK, "Zq81Lm0Pw3", BEARER):
        assert bad not in tail
    assert "[setup] bad pair" in tail and '"n": 1' in tail and "[live] ready" in tail


# ------------------------------------------------------------------ F29 C4a: the rate per session (requirement 4)

def test_b7_clientlog_rate_limit_holds_when_the_device_id_rotates(cenv):
    cenv.login()
    h = {"x-lv-csrf": cenv.csrf}
    codes = [cenv.c.post("/api/c/clientlog", content=upload(f"dev{i:05d}rotating"), headers=h).status_code
             for i in range(CL.RATE_N + 1)]
    assert codes[:-1] == [200] * CL.RATE_N and codes[-1] == 429, codes      # one session, RATE_N + 1 uploads in one window


def test_another_session_has_its_own_count(cenv):
    cenv.login()
    h = {"x-lv-csrf": cenv.csrf}
    for i in range(CL.RATE_N):
        assert cenv.c.post("/api/c/clientlog", content=upload(f"dev{i:05d}rotating"), headers=h).status_code == 200
    other = TestClient(cenv.app, base_url="https://testserver")
    csrf = other.post("/api/c/login", json={"key": LIVE_KEY}).json()["csrf"]
    assert other.post("/api/c/clientlog", content=upload("otherdevice00001"), headers={"x-lv-csrf": csrf}).status_code == 200


def test_store_counts_per_device_and_per_client(tmp_path):
    clock = Clock()
    st = CL.LogStore(tmp_path, "control", clock=clock)
    for i in range(CL.RATE_N):
        st.accept(upload(f"dev{i:05d}rotating"), client="sess-a")
    with pytest.raises(CL.Refused) as e:
        st.accept(upload("freshdevice00001"), client="sess-a")
    assert e.value.status == 429
    st.accept(upload("freshdevice00001"), client="sess-b")      # the refused upload did not count for the device
    clock.t += CL.RATE_WINDOW_S + 1
    st.accept(upload("freshdevice00002"), client="sess-a")      # a new window
    # the device count still applies on its own: one device id over several clients
    st2 = CL.LogStore(tmp_path / "b", "control", clock=Clock())
    for i in range(CL.RATE_N):
        st2.accept(upload("onedevice0000001"), client=f"sess-{i}")
    with pytest.raises(CL.Refused):
        st2.accept(upload("onedevice0000001"), client="sess-new")


def test_without_the_client_key_the_rate_is_per_device_as_before(tmp_path):
    st = CL.LogStore(tmp_path, "live", clock=Clock())
    for i in range(CL.RATE_N + 5):
        assert st.accept(upload(f"dev{i:05d}rotating"))["stored"] == 1      # the lv-live caller passes no second key (until T336)
    for _ in range(CL.RATE_N):
        st.accept(upload("onedevice0000001"))
    with pytest.raises(CL.Refused):
        st.accept(upload("onedevice0000001"))
    assert not any(k.startswith("c:") for k in st.rate)


def test_the_rate_map_stays_bounded_with_client_keys(tmp_path):
    clock = Clock()
    st = CL.LogStore(tmp_path, "control", clock=clock)
    for i in range(2100):
        st.check_rate(f"dev{i:08d}rotating", client=f"s{i}")
        clock.t += CL.RATE_WINDOW_S / 10      # each key is out of the window after ten steps
    assert len(st.rate) <= 2002


def test_the_day_cap_stays_global(tmp_path, monkeypatch):
    monkeypatch.setattr(CL, "DAY_CAP_BYTES", 800)
    st = CL.LogStore(tmp_path, "control", clock=Clock())
    big = [{"k": "err", "msg": "x " * 100}]
    st.accept(upload("devaaaaaaaaaaaa1", big), client="sess-a")
    st.accept(upload("devaaaaaaaaaaaa2", big), client="sess-b")
    with pytest.raises(CL.Refused) as e:
        st.accept(upload("devaaaaaaaaaaaa3", big), client="sess-c")
    assert e.value.status == 507


# ------------------------------------------------------------------ F29 C4b: capped sign-in and pair-claim bodies (requirement 5)

def test_b10_login_refuses_an_oversized_body(env):
    big = json.dumps({"key": "x", "pad": "A" * (2 * 2**20)})
    r = env.c.post("/api/c/login", content=big, headers=JSON_HDR)
    assert r.status_code == 413, r.status_code


def padded(field: str, value: str, size: int) -> bytes:
    """A JSON object with `field` and a pad field, exactly `size` bytes."""
    base = json.dumps({field: value, "pad": ""}).encode()
    out = json.dumps({field: value, "pad": "A" * (size - len(base))}).encode()
    assert len(out) == size
    return out


def test_pair_claim_refuses_an_oversized_body(env):
    big = json.dumps({"code": "x", "pad": "A" * (2 * 2**20)})
    assert env.c.post("/api/c/pair/claim", content=big, headers=JSON_HDR).status_code == 413


@pytest.mark.parametrize("url,field", [("/api/c/login", "key"), ("/api/c/pair/claim", "code")])
def test_one_byte_over_the_cap_is_413_even_with_a_good_value_and_without_a_length_header(env, url, field):
    body = padded(field, LIVE_KEY, S.AUTH_MAX_BODY_BYTES + 1)
    assert env.c.post(url, content=body, headers=JSON_HDR).status_code == 413

    def chunks():      # no Content-Length: chunked transfer, the stream count decides
        for i in range(0, len(body), 1000):
            yield body[i:i + 1000]
    assert env.c.post(url, content=chunks(), headers=JSON_HDR).status_code == 413


def test_a_login_body_at_the_cap_still_signs_in(env):
    r = env.c.post("/api/c/login", content=padded("key", LIVE_KEY, S.AUTH_MAX_BODY_BYTES), headers=JSON_HDR)
    assert r.status_code == 200 and r.json()["csrf"]


def test_a_pair_claim_body_at_the_cap_still_claims(env):
    env.login()
    code = env.post("/api/c/pair").json()["code"]
    phone = TestClient(env.app, base_url="https://testserver")
    r = phone.post("/api/c/pair/claim", content=padded("code", code, S.AUTH_MAX_BODY_BYTES), headers=JSON_HDR)
    assert r.status_code == 200 and r.json()["csrf"]


@pytest.mark.parametrize("url", ["/api/c/login", "/api/c/pair/claim"])
@pytest.mark.parametrize("content,headers", [
    (b"{nope", JSON_HDR),                          # not JSON
    (b"[]", JSON_HDR),                             # not an object
    (b"{}", JSON_HDR),                             # no field
    (b'{"key": 5, "code": 5}', JSON_HDR),          # not a string
    (b'{"key": "x", "code": "x"}', {}),            # no content type
    (b'{"key": "x", "code": "x"}', {"content-type": "text/plain"}),
])
def test_an_invalid_body_under_the_cap_keeps_its_status(env, url, content, headers):
    assert env.c.post(url, content=content, headers=headers).status_code == 422


def test_a_wrong_key_or_code_under_the_cap_is_still_401(env):
    assert env.c.post("/api/c/login", json={"key": "wrong"}).status_code == 401
    assert env.c.post("/api/c/pair/claim", json={"code": "ABCD2345"}).status_code == 401
