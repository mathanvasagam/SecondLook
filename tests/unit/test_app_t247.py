"""T247: the control app's screens (docs/AUDIT_C_T240.md 3.3, A to E and H) driven in node against the REAL control app.

`app.js` and `qr.js` run in node inside a small DOM stand-in (no browser, no third-party code); `fetch` and `EventSource` reach a real
`create_control_app` + `jobs.Manager` with a fake Modal runner, served by uvicorn on 127.0.0.1 (tests/unit/test_app_t226.py stays on the
mock). T250: T241's fields and routes are the real ones (`account.hf_ok`, POST /api/c/extend, /api/c/pair, /api/c/pair/claim,
/api/c/budget); an older server is the same app without the extend and pair routes. `live.warm`, `live.error` and `live.last_ready_s`
are written to the live state through `Manager.set_live`, as the Start job does. Setup and Start need a budget (C-66): the first-run
scenario sets it in the app, the others have the deploy's LV_BUDGET_USD. Also: the hand-over's 303 (server.py) and the APK's HTTP-error
handler (sources)."""
import base64
import json
import os
import pathlib
import shutil
import socket
import subprocess
import threading
import time

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from secondlook.control import auth
from secondlook.control import config as CC
from secondlook.control import runner as R
from secondlook.control import store as ST
from secondlook.control.jobs import Manager
from secondlook.control.server import create_control_app

ROOT = pathlib.Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "secondlook" / "control" / "static"
LVAPP = ROOT / "phone" / "lvapp"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

LIVE_KEY = "live-key-" + "k" * 30
TOKEN_ID, TOKEN_SECRET = "ak-TESTid0123456789", "as-" + "goodSECRET0123456789"      # built from parts: the secret scan must not match
HF_TOKEN = "hf_" + "goodTOKEN0123456789"
FERNET_KEY = base64.urlsafe_b64encode(b"0" * 32).decode()
LIVE_URL = "https://lv-live--web.modal.run"
OLD_SERVER_LACKS = ("/api/c/extend", "/api/c/pair", "/api/c/pair/claim")
FAILING = ["tests/unit/test_a.py::test_one", "tests/unit/test_b.py::test_two"]

try:
    import cryptography  # noqa: F401
    CIPHER = None
except ImportError:
    class _Cipher:
        def encrypt(self, b: bytes) -> bytes:
            return base64.urlsafe_b64encode(b[::-1])

        def decrypt(self, b: bytes) -> bytes:
            return base64.urlsafe_b64decode(b)[::-1]
    CIPHER = _Cipher()


class FakeRunner(R.Runner):
    def __init__(self) -> None:
        self.calls: list = []
        self.release_tests = threading.Event()
        self.tests = {"passed": 2660, "failed": 2, "failing": FAILING}

    def verify_account(self, token_id, token_secret):
        if not token_secret.startswith("as-good"):
            raise R.AccountError("Modal did not accept this token pair")
        return "ws-" + token_id[-4:]

    def verify_hf(self, token):
        return "tester"

    def spend(self, env, since=None):      # T241 (C-66): the Manager passes the budget's start date
        return {"used": 1.5, "left": 40.0}

    def create_secrets(self, env, secrets, log):
        self.calls.append("secrets")

    def create_missing_secrets(self, env, secrets, log):
        return []

    def create_volumes(self, env, log):
        self.calls.append("volumes")

    def create_dicts(self, env, log):      # T302
        self.calls.append("dicts")

    def deploy_control(self, env, log):      # T302
        self.calls.append("deploy_control")

    def restore(self, env, log):
        self.calls.append("restore")

    def is_deployed(self, env):
        return True

    def fetch_weights(self, hf_token, log):
        self.calls.append("weights")

    def deploy(self, env, log):
        self.calls.append("deploy")

    def run_unit_tests(self, env, log):
        self.calls.append("tests")
        self.release_tests.wait(20)
        return self.tests

    def live_url(self, env):
        return LIVE_URL

    def warm(self, env, log):
        self.calls.append("warm")

    def stop(self, env, log):
        self.calls.append("stop")


class Live:
    """The real control app on 127.0.0.1:<free port>, plus `/_t/...` routes the scenarios use to move the fakes."""

    def __init__(self, tmp_path, new_routes: bool = True) -> None:
        self.store = ST.Store(ST.FileBackend(tmp_path / "state.json"), FERNET_KEY, cipher=CIPHER)
        self.runner = FakeRunner()
        self.ready = threading.Event()
        self.cfg = CC.ControlCfg(ready_poll_s=0.05, ready_timeout_s=30.0, spend_cache_s=0.0)
        self.environ: dict = {}      # the deploy's environment (LV_BUDGET_USD), not the test process's
        self.mgr = Manager(self.store, self.runner, self.cfg, LIVE_KEY, probe=lambda url, key: self.ready.is_set(),
                           log_sink=lambda line: None, notify=lambda url, key: True, environ=self.environ)
        self.app = app = create_control_app(self.mgr, LIVE_KEY, self.cfg)
        if not new_routes:      # an older lv-control: without T241's extend and pair routes
            app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", "") not in OLD_SERVER_LACKS]
        mgr = self.mgr

        @app.post("/_t/live")
        async def t_live(request: Request) -> dict:
            mgr.set_live(**(await request.json()))
            return {"ok": True}

        @app.post("/_t/ready")
        def t_ready() -> dict:
            self.ready.set()
            return {"ok": True}

        @app.post("/_t/release_tests")
        def t_release() -> dict:
            self.runner.release_tests.set()
            return {"ok": True}

        import uvicorn
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.base = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off", timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.sock]}, daemon=True)
        self.thread.start()
        t0 = time.monotonic()
        while not self.server.started and time.monotonic() - t0 < 10:
            time.sleep(0.02)
        assert self.server.started

    def set_up_done(self, deploy_budget: bool = True) -> None:
        if deploy_budget:      # T241 (C-66): a deploy with LV_BUDGET_USD needs no budget step in the app
            self.environ["LV_BUDGET_USD"] = "50"
        self.store.set_account(TOKEN_ID, TOKEN_SECRET, "ws-6789")
        self.store.put_secret(ST.HF, HF_TOKEN)
        self.mgr.set_setup(state="done", last_run=time.time(), tests={"passed": 2662, "failed": 0, "failing": []})

    def run(self, scenario: str, search: str = "", hash_: str = "", phone: bool = False, no_get_set_cookie: bool = False) -> dict:
        cfg = {"base": self.base, "search": search, "hash": hash_, "phone": phone, "key": LIVE_KEY, "scenario": scenario,
               "html": (APP / "app.html").read_text(), "js": (APP / "app.js").read_text(), "qr": (APP / "qr.js").read_text(),
               "noGetSetCookie": no_get_set_cookie}
        # T304: the test server is on 127.0.0.1; a proxy from the environment (node >= 24 with NODE_USE_ENV_PROXY) must not carry it
        bypass = ",".join(x for x in (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "", "127.0.0.1,localhost") if x)
        env = {**os.environ, "NO_PROXY": bypass, "no_proxy": bypass}
        r = subprocess.run([NODE, "-e", DRIVER], input=json.dumps(cfg), capture_output=True, text=True, timeout=90, check=False, env=env)
        lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
        assert lines, r.stdout[-2000:] + r.stderr[-2000:]
        res = json.loads(lines[-1])
        assert res["ok"], res.get("error", "") + "\n" + r.stderr[-1500:]
        assert res["errors"] == [], res["errors"]      # no exception escaped the app
        return res

    def close(self) -> None:
        self.runner.release_tests.set()
        self.mgr.cancel.set()
        self.mgr.join(5)
        self.server.should_exit = True
        self.thread.join(5)


@pytest.fixture
def live(tmp_path):
    lv = Live(tmp_path)
    yield lv
    lv.close()


# The DOM stand-in, the fetch with a cookie jar, an EventSource over fetch, and the helpers `T` of the scenarios.
DRIVER = r'''
const fs = require("fs"), vm = require("vm");
const cfg = JSON.parse(fs.readFileSync(0, "utf8"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const errors = [];
process.on("unhandledRejection", (e) => errors.push("rejection: " + (e && e.stack || e)));
process.on("uncaughtException", (e) => errors.push("exception: " + (e && e.stack || e)));
class ClassList {
  constructor() { this.s = new Set(); }
  add(...c) { c.forEach((x) => this.s.add(x)); } remove(...c) { c.forEach((x) => this.s.delete(x)); }
  contains(c) { return this.s.has(c); }
  toggle(c, on) { if (on === undefined) on = !this.s.has(c); if (on) this.s.add(c); else this.s.delete(c); return on; }
}
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this._text = ""; this.classList = new ClassList(); this.dataset = {};
    this.style = {}; this.attrs = {}; this.listeners = {}; this.hidden = false; this.value = ""; this.disabled = false; this.scrollTop = 0;
    this.clientHeight = 0; this.scrollHeight = 0; this.type = ""; this.onclick = null; this.painted = 0; }
  set className(v) { this.classList.s = new Set(String(v).split(/\s+/).filter(Boolean)); }
  get className() { return [...this.classList.s].join(" "); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this._text = String(v); this.children = []; }
  append(...n) { for (const x of n) { if (typeof x === "string") { const t = new El("#text"); t._text = x; this.children.push(t); } else this.children.push(x); } }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; } removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  dispatch(t) { const ev = { type: t, target: this, preventDefault() {} }; (this.listeners[t] || []).forEach((f) => f(ev)); if (t === "click" && this.onclick) this.onclick(ev); }
  click() { if (!this.disabled) this.dispatch("click"); }
  focus() {} scrollIntoView() {}
  getContext() { const self = this; return { fillStyle: "", fillRect() { self.painted++; } }; }
}
// the page: every element with an id, the nav items, the selects' chosen option
const ids = {}, navs = [];
for (const m of cfg.html.matchAll(/<(\w+)\b([^>]*)>/g)) {
  const attrs = {};
  for (const a of m[2].matchAll(/([\w-]+)(?:="([^"]*)")?/g)) attrs[a[1]] = a[2] === undefined ? "" : a[2];
  if (!attrs.id && !(attrs.class || "").includes("navitem")) continue;
  const e = new El(m[1]);
  if (attrs.class) e.className = attrs.class;
  if ("hidden" in attrs) e.hidden = true;
  for (const k in attrs) if (k.startsWith("data-")) e.dataset[k.slice(5)] = attrs[k];
  if (attrs.type) e.type = attrs.type;
  if (m[1] === "select") {
    const body = cfg.html.slice(m.index, cfg.html.indexOf("</select>", m.index));
    const sel = /<option value="([^"]*)" selected>/.exec(body) || /<option value="([^"]*)"/.exec(body);
    e.value = sel ? sel[1] : "";
  }
  if (attrs.id) ids[attrs.id] = e; else navs.push(e);
}
const meta = new El("meta");
const docL = {}, winL = {};
const document = { getElementById: (id) => ids[id] || null, createElement: (t) => new El(t),
  querySelectorAll: (s) => (s === ".navitem" ? navs : []), querySelector: (s) => (s.startsWith("meta") ? meta : null),
  documentElement: { dataset: {} }, title: "", hidden: false,
  addEventListener(t, f) { (docL[t] = docL[t] || []).push(f); } };
const base = new URL(cfg.base);
let href = new URL("/app/" + (cfg.search || "") + (cfg.hash || ""), base);
const navigations = [];
const fire = (t) => (winL[t] || []).forEach((f) => f({ type: t, preventDefault() {} }));
const location = {
  get hash() { return href.hash; }, set hash(v) { href.hash = v; setTimeout(() => fire("hashchange"), 0); },
  get search() { return href.search; }, get pathname() { return href.pathname; }, get origin() { return href.origin; },
  get protocol() { return href.protocol; }, get hostname() { return href.hostname; },
  get href() { return href.href; }, set href(v) { navigations.push(String(v)); },
};
const history = { replaceState(_s, _t, u) { href = new URL(u, href); } };
class Storage { constructor() { this.m = new Map(); } getItem(k) { return this.m.has(k) ? this.m.get(k) : null; } setItem(k, v) { this.m.set(k, String(v)); } removeItem(k) { this.m.delete(k); } }
const jar = {}, requests = [];
const cookieHeader = () => Object.entries(jar).map(([k, v]) => k + "=" + v).join("; ");
// T304: Headers.getSetCookie is missing from older undici builds (Debian's nodejs uses the system's node-undici); the shim threw on
// every answer and the app said "Cannot reach the control service". Without it: the joined header, split only before "name=" (an
// Expires date has a comma too).
if (cfg.noGetSetCookie) delete Headers.prototype.getSetCookie;
const setCookies = (h) => (typeof h.getSetCookie === "function" ? h.getSetCookie()
  : (h.get("set-cookie") || "").split(/,\s*(?=[^;,=\s]+=)/).filter(Boolean));
const fetchErrors = [];
function takeCookies(r) {
  for (const c of setCookies(r.headers)) {
    const kv = c.split(";")[0], i = kv.indexOf("="), k = kv.slice(0, i).trim(), v = kv.slice(i + 1).trim();
    if (!v || v === '""' || /max-age=0/i.test(c)) delete jar[k]; else jar[k] = v;
  }
}
async function fetchShim(url, opts) {
  opts = opts || {};
  const u = new URL(url, href), headers = Object.assign({}, opts.headers || {}), ck = cookieHeader();
  if (ck) headers.Cookie = ck;
  requests.push({ method: opts.method || "GET", path: u.pathname + u.search, body: opts.body || null });
  try {
    const r = await fetch(u, { method: opts.method || "GET", headers, body: opts.body, redirect: "manual" });
    takeCookies(r);
    return r;
  } catch (e) {      // T304: the app only says "Cannot reach"; the cause goes into the failure message
    fetchErrors.push(u.pathname + ": " + String(e && e.stack || e) + (e && e.cause ? " | cause: " + String(e.cause) : ""));
    throw e;
  }
}
const sources = [];
class ES {
  constructor(url) { this.url = new URL(url, href); this.listeners = {}; this.onmessage = null; this.closed = false; this.last = ""; sources.push(this); this.run(); }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  close() { this.closed = true; if (this.ctrl) this.ctrl.abort(); }
  async run() {
    while (!this.closed) {
      try {
        this.ctrl = new AbortController();
        const headers = { Accept: "text/event-stream" }, ck = cookieHeader();
        if (ck) headers.Cookie = ck;
        if (this.last) headers["Last-Event-ID"] = this.last;
        const r = await fetch(this.url, { headers, signal: this.ctrl.signal });
        if (r.status === 200) {
          const dec = new TextDecoder(); let buf = "";
          for await (const chunk of r.body) {
            buf += dec.decode(chunk, { stream: true }); let i;
            while ((i = buf.indexOf("\n\n")) >= 0) { const block = buf.slice(0, i); buf = buf.slice(i + 2); this.handle(block); }
          }
        }
      } catch (e) { if (this.closed) return; }
      await sleep(100);
    }
  }
  handle(block) {
    let ev = "message"; const data = [];
    for (const line of block.split("\n")) {
      if (!line || line.startsWith(":")) continue;
      const k = line.split(":")[0], v = line.slice(k.length + 1).replace(/^ /, "");
      if (k === "event") ev = v; else if (k === "data") data.push(v); else if (k === "id") this.last = v;
    }
    if (!data.length) return;
    const m = { data: data.join("\n"), lastEventId: this.last };
    if (ev === "message") { if (this.onmessage) this.onmessage(m); } else (this.listeners[ev] || []).forEach((f) => f(m));
  }
}
const sandbox = { document, location, history, localStorage: new Storage(), sessionStorage: new Storage(), fetch: fetchShim, EventSource: ES,
  navigator: { userAgent: "node-test" }, console, URL, URLSearchParams, TextEncoder, setTimeout, clearTimeout, setInterval, clearInterval,
  matchMedia: (q) => ({ matches: cfg.phone ? q.includes("max-width") : false }),
  addEventListener(t, f) { (winL[t] = winL[t] || []).push(f); } };
sandbox.window = sandbox;
vm.createContext(sandbox);
const walk = (e) => [e, ...e.children.flatMap(walk)];
const T = {
  cfg, sleep, navigations, requests, jar, out: {}, win: sandbox,
  $: (id) => ids[id], text: (id) => ids[id].textContent,
  visible: (id) => !ids[id].classList.contains("hidden") && !ids[id].hidden,
  href: () => href.href,
  buttons: (id) => walk(ids[id]).filter((e) => e.tagName === "BUTTON"),
  btn(id, label) {
    const b = T.buttons(id).find((e) => e.textContent === label);
    if (!b) throw new Error("no button " + label + " in " + id + ": " + T.buttons(id).map((e) => e.textContent).join(" | "));
    return b;
  },
  click(id, label) { const b = label === undefined ? ids[id] : T.btn(id, label); if (b.disabled) throw new Error("disabled: " + (label || id)); b.click(); },
  submit(id) { ids[id].dispatch("submit"); },
  async until(fn, what, ms) {
    const t0 = Date.now();
    while (Date.now() - t0 < (ms || 10000)) { try { if (fn()) return; } catch (e) { /* not yet */ } await sleep(40); }
    throw new Error("timed out: " + what + " | label=" + T.text("state-label") + " | sub=" + T.text("state-sub") + " | gs=" + T.text("gs-list") +
                    " | error=" + T.text("error") + " | banner=" + T.text("banner") + " | signin=" + T.text("signin-error") + T.text("claim-error") +
                    " | node=" + process.version + " | fetch errors=" + fetchErrors.length + (fetchErrors.length ? ", last: " + fetchErrors[fetchErrors.length - 1] : ""));
  },
  poke() { (docL.visibilitychange || []).forEach((f) => f({})); },
  post: (path, body) => fetch(new URL(path, base), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) }).then((r) => r.json()),
  async signIn() {
    await T.until(() => !ids["view-signin"].hidden, "the sign-in screen");
    ids.key.value = cfg.key; T.submit("signin-form");
    await T.until(() => T.visible("shell"), "signed in");
  },
};
(async () => {
  let res;
  try {
    vm.runInContext(cfg.qr, sandbox, { filename: "qr.js" });
    vm.runInContext(cfg.js, sandbox, { filename: "app.js" });
    await new Function("T", "return (async () => {\n" + cfg.scenario + "\n})()")(T);
    await sleep(100);
    res = { ok: true, out: T.out };
  } catch (e) { res = { ok: false, error: String(e && e.stack || e), out: T.out }; }
  sources.forEach((s) => s.close());
  console.log(JSON.stringify({ ...res, errors, navigations, requests }));
  process.exit(0);
})();
'''


# ---------------------------------------------------------------------------------------------------- screens A and B (C-64, C-56)
@needs_node
def test_first_run_is_one_card_and_setup_shows_its_step_and_the_failed_tests(live):
    """C-64: Get started card, rows ticked in order, Set up disabled until 1 and 2; C-56: the steps move on the server's log events,
    `setup.tests.failing` is named, `account.hf_ok` ticks row 2."""
    res = live.run(r'''
      await T.signIn();
      await T.until(() => T.visible("getstarted") && !T.visible("state-card"), "the Get started card");
      T.out.first = T.text("gs-list");
      T.out.setupDisabled = T.btn("gs-list", "Set up").disabled;
      T.click("gs-list", "Connect");
      await T.until(() => !T.$("view-settings").hidden, "Settings");
      T.$("token-id").value = "ak-TESTid0123456789"; T.$("token-secret").value = "as-" + "goodSECRET0123456789"; T.submit("account-form");
      await T.until(() => !T.$("view-home").hidden && T.text("gs-list").includes("Connected to workspace ws-6789."), "back on Home, row 1 done");
      T.out.afterAccount = T.$("gs-list").children.map((li) => li.dataset.s);
      T.click("gs-list", "Add");
      await T.until(() => !T.$("view-settings").hidden, "Settings for the HF token");
      T.$("hf-token").value = "hf_" + "goodTOKEN0123456789"; T.submit("hf-form");
      await T.until(() => !T.$("view-home").hidden && T.text("gs-list").includes("Saved (user tester)."), "row 2 done");
      T.out.noBudget = T.text("gs-list"); T.out.setupNoBudget = T.btn("gs-list", "Set up").disabled;
      T.click("gs-list", "Set a budget");
      await T.until(() => !T.$("view-settings").hidden, "Settings for the budget");
      T.out.sBudget = T.text("s-budget");
      T.$("budget-usd").value = "50"; T.submit("budget-form");
      await T.until(() => !T.$("view-home").hidden && T.text("gs-list").includes("Budget $50.00 since "), "the budget on row 3");
      T.out.setupEnabled = !T.btn("gs-list", "Set up").disabled;
      T.click("gs-list", "Set up");
      await T.until(() => !T.$("view-progress").hidden, "the progress view");
      await T.until(() => T.$("steps").children.some((li) => li.dataset.s === "running" && li.textContent.startsWith("Running the tests")), "step 5 running");
      T.out.mid = T.$("steps").children.map((li) => li.dataset.s);
      T.click("progress-back");
      await T.until(() => T.text("gs-list").includes("Step 5 of 7: running the tests"), "the step line on Home");
      await T.post("/_t/release_tests");
      await T.until(() => T.text("gs-list").includes("Set up failed at step 5: 2 tests failed"), "the failure on Home");
      T.out.failed = T.text("gs-list");
      T.out.failedButtons = T.buttons("gs-list").map((b) => b.textContent);
    ''')
    o = res["out"]
    assert "1  Connect your Modal account" in o["first"] and "2  Add your Hugging Face token" in o["first"]
    assert "3  Set up (once; takes several minutes)" in o["first"] and "4  Start" in o["first"] and o["setupDisabled"] is True
    assert o["afterAccount"][:2] == ["done", "todo"] and o["setupEnabled"] is True
    assert "Set a budget first: the dollars Setup and Start may spend on your Modal account." in o["noBudget"] and o["setupNoBudget"] is True
    assert o["sBudget"].startswith("No budget is set.") and live.mgr.budget()["usd"] == 50.0 and live.mgr.budget()["source"] == "settings"
    assert o["mid"] == ["done", "done", "done", "done", "running", "pending", "pending"]      # T302: + deploying lv-control
    assert all(name in o["failed"] for name in FAILING) and o["failedButtons"][-2:] == ["Show log", "Try again"]
    assert [r["path"] for r in res["requests"] if r["method"] == "POST"][-1] == "/api/c/setup"
    assert all(TOKEN_SECRET not in json.dumps(r) or r["path"] == "/api/c/account" for r in res["requests"])


# ---------------------------------------------------------------------------------------------------- the cold-start preview (item 5)
@needs_node
def test_camera_preview_while_starting_is_asked_only_on_a_tap_and_stops(live):
    """No camera request until "Show camera preview"; Switch camera asks for the other lens; the stream stops when the page is hidden
    and when the service is ready (the preview box goes)."""
    live.set_up_done()
    res = live.run(r'''
      const asked = [], stopped = [];
      const stream = (n) => ({ getTracks: () => [{ stop: () => stopped.push(n) }] });
      T.win.navigator.mediaDevices = { getUserMedia: async (c) => { asked.push(c.video.facingMode); return stream(asked.length); } };
      await T.signIn();
      T.out.offBox = T.visible("preview-box");
      T.click("actions", "Start");
      await T.until(() => T.text("state-label") === "Starting", "Starting");
      T.out.box = T.visible("preview-box"); T.out.askedBefore = asked.length; T.out.videoBefore = T.visible("preview-video");
      T.click("preview-btn");
      await T.until(() => T.visible("preview-video"), "the preview");
      T.out.note = T.visible("preview-note"); T.out.btn = T.text("preview-btn"); T.out.muted = T.$("preview-video").muted;
      T.click("preview-flip");
      await T.until(() => asked.length === 2 && T.visible("preview-video"), "the other lens");
      T.win.document.hidden = true; T.poke(); T.win.document.hidden = false;
      T.out.afterHide = { video: T.visible("preview-video"), stopped: stopped.slice(), btn: T.text("preview-btn") };
      T.click("preview-btn");
      await T.until(() => T.visible("preview-video"), "the preview again");
      await T.post("/_t/ready");
      await T.until(() => T.text("state-label") === "Ready", "Ready");
      T.out.ready = { box: T.visible("preview-box"), video: T.visible("preview-video"), stopped: stopped.slice() };
      T.out.asked = asked;
    ''')
    assert res["ok"], res
    o = res["out"]
    assert o["offBox"] is False and o["box"] is True and o["askedBefore"] == 0 and o["videoBefore"] is False
    assert o["note"] is True and o["btn"] == "Hide camera preview" and o["muted"] is True
    assert o["afterHide"] == {"video": False, "stopped": [1, 2], "btn": "Show camera preview"}
    assert o["ready"] == {"box": False, "video": False, "stopped": [1, 2, 3]} and o["asked"] == ["user", "environment", "environment"]


# ---------------------------------------------------------------------------------------------------- screens C, D, E, H (C-57, C-58, C-62)
@needs_node
def test_open_param_start_progress_ready_hand_over_extend_and_stop(live):
    live.set_up_done()
    res = live.run(r'''
      await T.signIn();
      await T.until(() => T.text("banner").includes("The live system is off. Press Start; the dashboard opens by itself when it is ready"), "the ?open message");
      T.out.offBanner = T.text("banner"); T.out.href = T.href();
      T.out.offSub = T.text("state-sub");
      T.click("actions", "Start");
      await T.until(() => T.text("state-label") === "Starting", "Starting");
      await T.post("/_t/live", { warm: { done: 3, total: 9, label: "loading the proposer model" }, last_ready_s: 208 });
      await T.until(() => T.text("state-step") === "Step 3 of 9: loading the proposer model", "the warm step");
      T.out.startSub = T.text("state-sub"); T.out.hint = T.text("state-hint"); T.out.bar = T.$("warm-bar").style.width;
      await T.post("/_t/ready");
      await T.until(() => T.navigations.length > 0, "the hand-over");
      T.out.nav = T.navigations.slice();
      await T.until(() => T.text("state-label") === "Ready", "Ready");
      T.out.readySub = T.text("state-sub");
      T.out.readyButtons = T.buttons("actions").map((b) => b.textContent);
      T.click("actions", "Add 30 minutes");
      await T.until(() => T.text("banner") === "Added 30 minutes.", "extended");
      await T.post("/_t/live", { until: Date.now() / 1000 + 200 });
      await T.until(() => T.visible("endsoon"), "the five-minute banner");
      T.out.endsoon = T.text("endsoon");
      T.click("actions", "Stop");
      T.out.confirm = T.visible("stop-confirm");      // its words are static html (not in the stand-in)
      T.click("stop-yes");
      await T.until(() => T.text("banner") === "Stopping." || T.text("banner") === "The live system is off. Nothing is billed.", "Stopping.");
      await T.until(() => T.text("banner") === "The live system is off. Nothing is billed." && T.text("state-label") === "Off", "stopped");
      await T.post("/_t/live", { error: "the confirm stack ran out of GPU memory" });
      await T.until(() => T.text("state-label") === "Start failed", "the failed Start");
      T.out.failSub = T.text("state-sub"); T.out.failButtons = T.buttons("actions").map((b) => b.textContent);
      await T.post("/_t/live", { error: "The start job could not be launched. Nothing is running." });      // jobs.py's own wording
      await T.until(() => T.text("state-sub").includes("launched"), "the second reason");
      T.out.failSub2 = T.text("state-sub");
    ''', search="?open=dash")
    o = res["out"]
    assert o["offBanner"] == "The live system is off. Press Start; the dashboard opens by itself when it is ready (about 4 minutes)."
    assert "open=" not in o["href"] and o["offSub"] == "The live system is off. Nothing is billed."
    assert o["startSub"] == "Starting. About 3 minutes (last time 3 min 28 s)." and o["hint"] == "Keep this screen open; it chimes when ready."
    assert o["bar"] == "33%" and o["nav"] == ["/api/c/handoff?to=dash"]
    assert o["readySub"].startswith("Ready. Stops by itself at ")
    assert o["readyButtons"] == ["Open the dashboard", "Use this computer's camera", "Add 30 minutes", "Stop"]
    assert [json.loads(r["body"]) for r in res["requests"] if r["path"] == "/api/c/extend"] == [{"minutes": 30}]
    assert any(a["what"] == "extend" and a["result"] == "+30 min" for a in live.mgr.audit_tail()) and o["endsoon"].startswith("The live system stops in 4 minutes.") and "Add 30 minutes" in o["endsoon"]
    assert o["confirm"] is True and "stop" in live.runner.calls
    assert o["failSub"] == "Start failed: the confirm stack ran out of GPU memory. Nothing is running." and o["failButtons"] == ["Try again", "Show log"]
    assert o["failSub2"] == "Start failed: The start job could not be launched. Nothing is running."      # T250: said once


@needs_node
def test_a_phone_that_starts_opens_the_camera_page_by_itself_and_the_ready_buttons_say_phone(live):
    live.set_up_done()
    res = live.run(r'''
      await T.signIn();
      await T.until(() => T.text("state-label") === "Off", "Off");
      T.click("actions", "Start");
      await T.until(() => T.text("state-label") === "Starting", "Starting");
      await T.post("/_t/ready");
      await T.until(() => T.navigations.length > 0, "the hand-over");
      await T.until(() => T.text("state-label") === "Ready", "Ready");
      T.out.buttons = T.buttons("actions").map((b) => b.textContent);
    ''', phone=True)
    assert res["navigations"] == ["/api/c/handoff?to=cam"]
    assert res["out"]["buttons"][:2] == ["Use this phone as the camera", "Open the dashboard"]


@needs_node
def test_start_without_a_budget_says_so_and_leads_to_the_budget_in_settings(live):
    """T250 (C-66 of T241 with T247's screens): set up, but neither Settings nor LV_BUDGET_USD holds a budget."""
    live.set_up_done(deploy_budget=False)
    res = live.run(r'''
      await T.signIn();
      await T.until(() => T.text("state-label") === "Off", "Off");
      T.out.line = T.text("budget-line");
      T.click("actions", "Start");
      await T.until(() => T.visible("error"), "the refused Start");
      T.out.err = T.text("error");
      T.click("error", "Set a budget");
      await T.until(() => !T.$("view-settings").hidden, "the budget form");
      T.$("budget-usd").value = "25.5"; T.$("budget-since").value = "2026-01-02"; T.submit("budget-form");
      await T.until(() => T.text("banner").startsWith("Budget saved"), "saved");
      T.out.banner = T.text("banner"); T.out.sBudget = T.text("s-budget");
      T.click("progress-back");      // its handler goes Home (the nav links are not in the stand-in)
      await T.until(() => !T.$("view-home").hidden, "Home");
      T.click("actions", "Start");
      await T.until(() => T.text("state-label") === "Starting", "Starting");
    ''')
    o = res["out"]
    assert o["line"] == "Set a budget in Settings."
    assert o["err"] == "No budget is set. Set a budget in Settings; nothing was started.Set a budget"      # the text and its button
    assert o["banner"] == "Budget saved: $25.50 since 2 Jan." and o["sBudget"].startswith("Budget $25.50 since 2 Jan")
    assert live.mgr.budget() == {"usd": 25.5, "since": "2026-01-02T00:00:00+00:00", "source": "settings"}
    posts = [r["path"] for r in res["requests"] if r["method"] == "POST"]
    assert posts.count("/api/c/start") == 2 and "/api/c/budget" in posts


@needs_node
def test_ready_without_start_here_does_not_hand_over(live):
    live.set_up_done()
    live.mgr.set_live(state="ready", url=LIVE_URL, until=time.time() + 3600, ready_at=time.time())
    res = live.run(r'''
      await T.signIn();
      await T.until(() => T.text("state-label") === "Ready", "Ready");
      await T.sleep(300);
      T.click("actions", "Open the dashboard");
    ''')
    assert res["navigations"] == ["/api/c/handoff?to=dash"]      # only on the tap


@needs_node
def test_the_driver_keeps_the_session_cookie_on_a_node_without_get_set_cookie(live):
    """T304: the Setup container's node failed every request of these scenarios ("Cannot reach the control service"): the driver's cookie
    jar called Headers.getSetCookie, which older undici builds lack. The same sign-in, status and sign-out with it removed."""
    live.set_up_done()
    live.mgr.set_live(state="ready", url=LIVE_URL, until=time.time() + 3600, ready_at=time.time())
    res = live.run(r'''
      T.out.had = typeof Headers.prototype.getSetCookie;
      await T.signIn();
      await T.until(() => T.text("state-label") === "Ready", "Ready");
      T.out.jar = Object.keys(T.jar);
      T.click("logout");
      await T.until(() => !T.$("view-signin").hidden, "signed out");
      T.out.after = Object.keys(T.jar);
    ''', no_get_set_cookie=True)
    o = res["out"]
    assert o["had"] == "undefined" and o["jar"] == [auth.COOKIE] and o["after"] == []
    assert "/api/c/logout" in [r["path"] for r in res["requests"] if r["method"] == "POST"]


# ---------------------------------------------------------------------------------------------------- Add a device (C-63)
@needs_node
def test_add_a_device_shows_a_code_and_a_qr_and_the_new_device_joins_with_the_fragment(live):
    live.set_up_done()
    first = live.run(r'''
      await T.signIn();
      await T.until(() => T.visible("pair-card"), "the Add a device card");
      T.click("pair-btn");
      await T.until(() => T.visible("pair-box"), "the code");
      T.out.code = T.text("pair-code-text"); T.out.text = T.text("pair-text"); T.out.left = T.text("pair-left");
      T.out.painted = T.$("pair-qr").painted; T.out.width = T.$("pair-qr").width;
    ''')
    o = first["out"]
    code = o["code"]      # the real route's code (T241: one use, 2 minutes)
    assert len(code) == live.cfg.pair_len and all(c in auth.PAIR_ALPHABET for c in code) and o["painted"] > 100 and o["width"] > 0
    assert [json.loads(a["body"] or "null") for a in first["requests"] if a["path"] == "/api/c/pair"] == [{}]
    assert o["text"] == "Scan with the other device's camera. It opens already signed in. The code works once, for 2 minutes."
    assert o["left"].startswith("Works for 1:") or o["left"].startswith("Works for 2:")
    joined = live.run(r'''
      await T.until(() => T.visible("shell"), "signed in by the code");
      T.out.href = T.href(); T.out.label = T.text("state-label");
    ''', hash_="#pair=" + code)
    assert "pair=" not in joined["out"]["href"] and joined["out"]["label"] == "Off"
    assert [r["path"] for r in joined["requests"]].count("/api/c/pair/claim") == 1
    assert all(code not in r["path"] for r in joined["requests"])      # the code never in a URL
    again = live.run(r'''
      await T.until(() => T.visible("claim-error"), "the refused code");
      T.out.err = T.text("claim-error"); T.out.signin = !T.$("view-signin").hidden;
    ''', hash_="#pair=" + code)
    assert again["out"]["signin"] and again["out"]["err"] == "That code is not right or has expired. Show a new code on the other device."


@needs_node
def test_wrong_key_says_so_and_routes_the_server_lacks_are_named(tmp_path):
    lv = Live(tmp_path, new_routes=False)
    try:
        lv.set_up_done()
        lv.mgr.set_live(state="ready", url=LIVE_URL, until=time.time() + 3600, ready_at=time.time())
        res = lv.run(r'''
          await T.until(() => !T.$("view-signin").hidden, "sign in");
          T.$("key").value = "wrong-key-123"; T.submit("signin-form");
          await T.until(() => T.visible("signin-error"), "the wrong key");
          T.out.wrong = T.text("signin-error");
          await T.signIn();
          await T.until(() => T.text("state-label") === "Ready", "Ready");
          T.click("actions", "Add 30 minutes");
          await T.until(() => T.visible("error"), "the missing route");
          T.out.extend = T.text("error");
          T.click("pair-btn");
          await T.until(() => T.text("error").includes("Adding a device"), "the missing pair route");
          T.out.pair = T.text("error");
        ''')
    finally:
        lv.close()
    o = res["out"]
    assert o["wrong"].startswith("That key is not right.")
    assert o["extend"].startswith("Adding time needs a newer control service. Nothing was changed.")
    assert o["pair"].startswith("Adding a device needs a newer control service.")


# ---------------------------------------------------------------------------------------------------- the hand-over's 303 (C-57)
NAV = {"accept": "text/html,application/xhtml+xml", "sec-fetch-mode": "navigate"}


def test_handoff_sends_a_page_load_that_cannot_hand_over_to_the_app(tmp_path):
    lv = Live(tmp_path, new_routes=False)
    try:
        c = TestClient(lv.app, base_url="https://testserver")
        r = c.get("/api/c/handoff?to=dash", headers=NAV, follow_redirects=False)      # not signed in
        assert r.status_code == 303 and r.headers["location"] == "/ui/#/live"      # one app: the live view
        assert c.get("/api/c/handoff?to=dash", follow_redirects=False).status_code == 401      # a script keeps the JSON answer
        assert c.post("/api/c/login", json={"key": LIVE_KEY}).status_code == 200
        r = c.get("/api/c/handoff?to=cam", headers=NAV, follow_redirects=False)      # stopped
        assert r.status_code == 303 and r.headers["location"] == "/ui/?open=cam" and r.headers["cache-control"] == "no-store"
        assert c.get("/api/c/handoff?to=cam", follow_redirects=False).status_code == 409
        r = c.get("/api/c/handoff?to=evil", headers=NAV, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/ui/?open=dash"
        assert c.get("/api/c/handoff?to=evil", follow_redirects=False).status_code == 400
        lv.set_up_done()
        lv.mgr.set_live(state="ready", url=LIVE_URL, until=time.time() + 3600)
        r = c.get("/api/c/handoff?to=cam", headers=NAV, follow_redirects=False)
        assert r.status_code == 200 and f"action='{LIVE_URL}/auth/handoff'" in r.text      # the checks of the hand-over are unchanged
        assert "token=" not in r.headers.get("location", "")
    finally:
        lv.close()


# ---------------------------------------------------------------------------------------------------- files
def test_qr_module_is_the_dashboards_encoder_and_is_cached_with_the_shell():
    qr = (APP / "qr.js").read_text()
    dash = (ROOT / "src" / "secondlook" / "watch" / "static" / "dash.js").read_text()
    body = qr[qr.index("  function qrMatrix(text) {"):qr.index("  function drawQr(")]
    assert body.strip() and body in dash      # one encoder, copied unchanged
    html = (APP / "app.html").read_text()
    assert html.index('src="qr.js"') < html.index('src="app.js"')
    assert 'href="#/live"' not in html      # screen E: no separate Live tab


@needs_node
def test_qr_module_parses():
    r = subprocess.run([NODE, "--check", str(APP / "qr.js")], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_apk_goes_back_to_the_control_app_on_an_http_error_of_a_live_page():
    java = (LVAPP / "src" / "com" / "livevocab" / "app" / "MainActivity.java").read_text()
    i = java.index("public void onReceivedHttpError(")
    fn = java[i:java.index("\n            }\n", i)]
    assert "r.isForMainFrame()" in fn and "loadUrl(startUrl)" in fn and "getStatusCode() < 400" in fn
    assert "Origins.originOf(Uri.parse(startUrl))" in fn      # an error of the control app itself does not reload it (no loop)
    assert "import android.webkit.WebResourceResponse;" in java
