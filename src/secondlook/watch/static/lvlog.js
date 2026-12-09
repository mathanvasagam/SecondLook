/* T251: the client log of every SecondLook page (control app, APK, camera page, dashboard). One copy: lv-live serves it at
   /static/lvlog.js, lv-control at /app/lvlog.js.

   A ring buffer (CAP entries, kept in localStorage so a crash or a reload keeps it) of JS errors, unhandled rejections, failed fetches,
   WebSocket opens and closes (with the close code), state changes, timings, rates (frames sent / received every 10 s, round trips) and
   device facts. Uploaded in batches every 30 s, at once on an error, and with sendBeacon when the page is hidden.

   Never logged: keys, tokens, cookies, passwords, session ids, codes, images, audio. URLs lose their query and fragment, fields whose
   name looks like a secret are dropped, strings are cut to 300 characters, and an instruction or a spoken question is logged only as its
   length and a short hash (audit C-31). The server redacts everything again (src/secondlook/control/clientlog.py).

   Use: LVLog.init({endpoint: "/api/clientlog", page: "cam", ver: "t251", csrf: () => token});
        LVLog.state("screen", "home"); LVLog.timing("ready_ms", 1234); LVLog.instr("instruction", text); LVLog.rtt(ms);
        LVLog.report(note).then(ok => ...); LVLog.reportButton(button, statusNode);
   The APK calls LVLog.native(level, message, source, line), LVLog.pageError(url, code, description), LVLog.crash(kind, text). */
(function (root) {
  "use strict";
  if (root.LVLog && root.LVLog.__lv) return;
  const CAP = 2000, MAX_STR = 300, BATCH = 300, EVERY_MS = 30000, MIN_GAP_MS = 10000, ERROR_GAP_MS = 2000, RATE_MS = 10000;
  const SAVE_MS = 2000, KEY_BUF = "lv_log_buf", KEY_DEV = "lv_log_dev";
  const URGENT = { err: 1, rej: 1, crash: 1, anr: 1, load: 1, report: 1 };      // these go first in a batch
  const SECRET = /key|token|cookie|auth|session|pass|code|csrf|secret|credential|signature|vapid|endpoint|fingerprint|embedding/i;
  const BINARY = /image|jpeg|jpg|png|frame_data|audio|pcm|wav|blob/i;
  const TEXT = /^(text|instruction|question|transcript|say|heard|utterance|query|answer|prompt)$/i;
  const URL_RE = /\b(?:https?|wss?):\/\/[^\s"'<>]+/gi;
  const KV = /\b(key|token|cookie|auth\w*|session\w*|pass\w*|code|csrf|secret|sid)\s*[=:]\s*\S+/gi;
  const DATA = /data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+/gi;
  const B64 = /[A-Za-z0-9+/_-]{40,}={0,2}/g;
  const INSTR = /^(watch|tell me|alert|notify|let me know|warn|when|if|stop watching|remember|who|what|where|did|is|was|has|how|why|p\d+\b)/;
  const now = () => Date.now();
  const store = (() => { try { const s = root.localStorage; s.getItem("x"); return s; } catch (e) { return null; } })();

  function stripUrl(u) {
    return String(u).replace(URL_RE, (m) => {
      m = m.split("#")[0].split("?")[0];
      const i = m.indexOf("://"), rest = m.slice(i + 3), j = rest.indexOf("/");
      let host = j < 0 ? rest : rest.slice(0, j);
      host = host.slice(host.lastIndexOf("@") + 1);
      return m.slice(0, i + 3) + host + (j < 0 ? "" : rest.slice(j));
    });
  }
  function cleanStr(s) {
    s = String(s).replace(DATA, "[data]");
    s = stripUrl(s).replace(KV, (m, k) => k + "=[x]").replace(B64, "[x]");
    return s.length > MAX_STR ? s.slice(0, MAX_STR) : s;
  }
  // FNV-1a 32 bit: a short hash computed at once (sha256 through crypto.subtle is async); the server keeps a "len=" value as it is
  function fnv(s) {
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return ("0000000" + h.toString(16)).slice(-8);
  }
  function hashed(s) { s = String(s); return "len=" + s.length + " #" + fnv(s); }
  function isInstruction(s) { const t = String(s).trim().toLowerCase(); return INSTR.test(t) || t.indexOf("?") >= 0; }
  function redact(v, depth, name) {
    if (v === null || v === undefined || typeof v === "boolean") return v === undefined ? null : v;
    if (typeof v === "number") return isFinite(v) ? v : null;
    if (typeof v === "string") return TEXT.test(name || "") && v.indexOf("len=") !== 0 ? hashed(v) : cleanStr(v);
    if (depth >= 3) return null;
    if (Array.isArray(v)) return v.slice(0, 30).map((x) => redact(x, depth + 1, name));
    if (typeof v === "object") return redactObj(v, depth + 1);
    return cleanStr(String(v));
  }
  function redactObj(o, depth) {
    const out = {};
    let n = 0;
    for (const k in o) {
      if (!Object.prototype.hasOwnProperty.call(o, k)) continue;
      if (n++ >= 30) break;
      if (SECRET.test(k) || BINARY.test(k)) continue;
      out[String(k).slice(0, 40)] = redact(o[k], depth || 0, k);
    }
    return out;
  }

  function randomId(n) {
    const a = new Uint8Array(n);
    try { root.crypto.getRandomValues(a); } catch (e) { for (let i = 0; i < n; i++) a[i] = Math.floor(Math.random() * 256); }
    return Array.from(a, (b) => ("0" + b.toString(16)).slice(-2)).join("");
  }
  function deviceId() {
    let d = store && store.getItem(KEY_DEV);
    if (!d || !/^[a-z0-9]{16,32}$/.test(d)) { d = randomId(8); if (store) try { store.setItem(KEY_DEV, d); } catch (e) { /* full */ } }
    return d;
  }

  const L = {
    __lv: true, buf: [], seq: 0, sent: 0, cfg: null, tab: randomId(4), device: null, lastUp: 0, timer: null, saveTimer: null,
    upTimer: null, busy: false, offUntil: 0, counts: {}, rtts: [], fetch: null,
  };
  try {
    const old = store && JSON.parse(store.getItem(KEY_BUF) || "[]");
    if (Array.isArray(old)) L.buf = old.slice(-CAP);
    L.seq = L.buf.length ? L.buf[L.buf.length - 1].s || 0 : 0;
  } catch (e) { L.buf = []; }

  function save() {
    L.saveTimer = null;
    if (!store) return;
    try { store.setItem(KEY_BUF, JSON.stringify(L.buf)); }
    catch (e) { L.buf = L.buf.slice(-Math.floor(CAP / 2)); }      // the storage is full: keep the newer half
  }
  function saveSoon() { if (!L.saveTimer) L.saveTimer = setTimeout(save, SAVE_MS); }

  // one entry: O(1) work (an object, a push, a shift at the cap); the storage write is batched (SAVE_MS)
  function add(k, fields, urgent) {
    const e = redactObj(fields || {}, 0);
    e.k = k; e.t = now(); e.s = ++L.seq; e.p = L.cfg ? L.cfg.page : "other";
    L.buf.push(e);
    if (L.buf.length > CAP) L.buf.shift();      // the oldest goes past the cap
    saveSoon();
    if (urgent) uploadSoon(ERROR_GAP_MS);
    return e;
  }

  // not yet uploaded (`u` marks an uploaded entry): errors and reports first, then the oldest
  function pending() {
    const p = L.buf.filter((e) => !e.u);
    return p.filter((e) => URGENT[e.k]).concat(p.filter((e) => !URGENT[e.k])).slice(0, BATCH);
  }
  function markSent(entries) { for (const e of entries) e.u = 1; L.sent += entries.length; }
  function wire(entries) { return entries.map((e) => { const c = Object.assign({}, e); delete c.u; return c; }); }
  function body(entries) {
    const b = { device: L.device, tab: L.tab, page: L.cfg.page, ver: L.cfg.ver || "", entries: entries };
    const c = L.cfg.csrf ? L.cfg.csrf() : null;
    if (c) b.csrf = c;      // lv-control: sendBeacon cannot send the X-LV-CSRF header, so the token may come in the body
    return JSON.stringify(b);
  }
  function uploadSoon(gap) {
    if (!L.cfg) return;
    const at = Math.max(now(), L.lastUp + gap);
    if (L.upTimer) {
      if (L.upAt <= at) return;      // one is due sooner already
      clearTimeout(L.upTimer);      // an error moves the next upload forward
    }
    L.upAt = at;
    L.upTimer = setTimeout(() => { L.upTimer = null; upload(false, gap); }, at - now());
  }
  // force: Report a problem, a crash report (at once); otherwise at most one upload per `gap` (10 s; 2 s after an error)
  async function upload(force, gap) {
    if (!L.cfg || !L.cfg.endpoint || L.busy) return false;
    if (!force && now() < L.offUntil) return false;
    if (!force && now() - L.lastUp < (gap || MIN_GAP_MS)) { uploadSoon(gap || MIN_GAP_MS); return false; }
    const entries = pending();
    if (!entries.length) return true;
    L.busy = true; L.lastUp = now();
    try {
      const headers = { "Content-Type": "application/json" };
      const c = L.cfg.csrf ? L.cfg.csrf() : null;
      if (c) headers["X-LV-CSRF"] = c;
      const r = await L.fetch.call(root, L.cfg.endpoint, { method: "POST", headers: headers, body: body(wire(entries)), credentials: "same-origin",
                                                          keepalive: true, __lvlog: true });
      if (r.ok) { markSent(entries); saveSoon(); if (pending().length) uploadSoon(MIN_GAP_MS); return true; }
      L.offUntil = now() + (r.status === 401 || r.status === 403 ? 60000 : r.status === 429 ? 30000 : 10000);
      return false;
    } catch (e) { L.offUntil = now() + 10000; return false; }
    finally { L.busy = false; }
  }
  function beacon() {
    if (!L.cfg || !L.cfg.endpoint || !root.navigator || !navigator.sendBeacon) return;
    const entries = pending();
    if (!entries.length) return;
    try {
      if (navigator.sendBeacon(L.cfg.endpoint, new Blob([body(wire(entries))], { type: "application/json" }))) {
        markSent(entries);
      }
    } catch (e) { /* the next load uploads them */ }
    save();
  }

  // ---------------------------------------------------------------- what is captured by itself
  function own(url) { return L.cfg && L.cfg.endpoint && String(url).indexOf(L.cfg.endpoint) >= 0; }
  function wrapFetch() {
    if (!root.fetch || L.fetch) return;
    L.fetch = root.fetch;
    root.fetch = function (input, init) {
      const url = typeof input === "string" ? input : (input && input.url) || "";
      const method = (init && init.method) || (input && input.method) || "GET";
      if ((init && init.__lvlog) || own(url)) return L.fetch.apply(this, arguments);
      const t0 = now();
      return L.fetch.apply(this, arguments).then((r) => {
        if (!r.ok) add("fetch", { url: url, method: method, status: r.status, ms: now() - t0 }, r.status >= 500);
        return r;
      }, (err) => {
        add("fetch", { url: url, method: method, failed: (err && err.name) || "error", ms: now() - t0 }, true);
        throw err;
      });
    };
  }
  function wrapSocket() {
    const WS = root.WebSocket;
    if (!WS || WS.__lv) return;
    function LvSocket(url, protocols) {
      const ws = protocols === undefined ? new WS(url) : new WS(url, protocols);
      const path = cleanStr(String(url).replace(/^wss?:\/\/[^/]+/, "")), t0 = now();
      ws.addEventListener("open", () => add("ws", { path: path, ev: "open", ms: now() - t0 }));
      ws.addEventListener("close", (e) => add("ws", { path: path, ev: "close", close: e.code, clean: e.wasClean, reason_len: (e.reason || "").length,
                                                      open_s: Math.round((now() - t0) / 1000) }, e.code !== 1000 && e.code !== 1001 && e.code !== 4503));
      ws.addEventListener("message", (e) => { if (typeof e.data !== "string") count(path + " recv"); });
      const send = ws.send;
      ws.send = function (d) { if (typeof d !== "string") count(path + " sent"); return send.apply(ws, arguments); };
      return ws;
    }
    LvSocket.prototype = WS.prototype;
    ["CONNECTING", "OPEN", "CLOSING", "CLOSED"].forEach((k) => { LvSocket[k] = WS[k]; });
    LvSocket.__lv = true;
    root.WebSocket = LvSocket;
  }
  function count(name) { L.counts[name] = (L.counts[name] || 0) + 1; }
  function pct(a, q) { const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; }
  function rates() {
    for (const name in L.counts) add("rate", { name: name, fps: Math.round(L.counts[name] / (RATE_MS / 1000) * 10) / 10 });
    L.counts = {};
    if (L.rtts.length) { add("rtt", { n: L.rtts.length, p50: Math.round(pct(L.rtts, 0.5)), p95: Math.round(pct(L.rtts, 0.95)) }); L.rtts = []; }
  }

  function device() {
    const c = root.navigator && navigator.connection;
    add("device", { ua: root.navigator ? navigator.userAgent : "", w: root.screen ? screen.width : 0, h: root.screen ? screen.height : 0,
                    dpr: root.devicePixelRatio || 1, net: c ? c.effectiveType || c.type || "" : "", apk: !!root.LVNative,
                    page_url: root.location ? stripUrl(location.href) : "" });
  }

  // ---------------------------------------------------------------- the API
  L.init = function (cfg) {
    if (L.cfg) return L;
    L.cfg = Object.assign({ page: "other", ver: "" }, cfg || {});
    if (L.cfg.page === "app" && root.LVNative) L.cfg.page = "apk";      // the control app inside the Android shell
    L.device = deviceId();
    wrapFetch();
    if (!L.fetch) L.fetch = root.fetch;
    if (L.cfg.sockets !== false) wrapSocket();
    root.addEventListener("error", (e) => {
      if (e && e.target && e.target !== root && e.target.tagName) { add("err", { what: "resource", tag: e.target.tagName, src: e.target.src || e.target.href || "" }, true); return; }
      add("err", { msg: e.message || "", src: e.filename || "", line: e.lineno || 0, col: e.colno || 0, stack: e.error && e.error.stack ? e.error.stack : "" }, true);
    }, true);
    root.addEventListener("unhandledrejection", (e) => {
      const r = e && e.reason;
      add("rej", { msg: r && r.message ? r.message : String(r), name: r && r.name ? r.name : "", stack: r && r.stack ? r.stack : "" }, true);
    });
    if (root.document) {
      document.addEventListener("visibilitychange", () => {
        add("state", { name: "visible", value: document.visibilityState });
        if (document.visibilityState === "hidden") beacon();
      });
    }
    root.addEventListener("pagehide", beacon);
    device();
    L.timer = setInterval(() => upload(false, MIN_GAP_MS), EVERY_MS);
    setInterval(rates, RATE_MS);
    L.lastUp = now();
    uploadSoon(MIN_GAP_MS);      // what an earlier load left (a crash, a reload) goes up 10 s after the load
    return L;
  };
  L.add = (k, fields) => add(String(k).replace(/[^a-z_]/g, "").slice(0, 16) || "note", fields);
  L.state = (name, value, extra) => add("state", Object.assign({ name: name, value: value }, extra || {}));
  L.timing = (name, ms, extra) => add("timing", Object.assign({ name: name, ms: Math.round(ms) }, extra || {}));
  L.rtt = (ms) => { if (isFinite(ms)) { L.rtts.push(ms); if (L.rtts.length > 500) L.rtts.shift(); } };
  L.count = count;
  L.error = (what, err) => add("err", { what: what, msg: err && err.message ? err.message : String(err || ""), name: err && err.name ? err.name : "" }, true);
  L.instr = (what, text, extra) => add("instr", Object.assign({ what: what, text: hashed(text || "") }, extra || {}));
  L.native = (level, message, source, line) => add("native", { level: String(level || ""), msg: message, src: source, line: line || 0 },
                                                    /error/i.test(String(level)));
  L.pageError = (url, status, description) => add("load", { url: url, status: status, msg: description }, true);
  L.crash = (kind, text) => { add(kind === "anr" ? "anr" : "crash", { msg: text }, false); save(); return upload(true); };
  L.report = function (note) {
    note = note == null ? "" : String(note).replace(/[\r\n]+/g, " ").trim();
    add("report", { note: note ? (isInstruction(note) ? hashed(note) : cleanStr(note)) : "", marked: true });
    save();
    return upload(true);
  };
  L.reportButton = function (btn, status, ask) {
    if (!btn) return;
    btn.addEventListener("click", async () => {
      const note = ask === false || !root.prompt ? "" : root.prompt("What went wrong? (optional, one line)") || "";
      const ok = await L.report(note);
      if (status) status.textContent = ok ? "Sent. The logs from this device are saved." : "Saved on this device. It is sent when the connection is back.";
    });
  };
  L.flush = () => upload(true);
  L._t = { redactObj: redactObj, cleanStr: cleanStr, stripUrl: stripUrl, hashed: hashed, isInstruction: isInstruction, pending: pending, save: save,
           rates: rates, beacon: beacon, CAP: CAP };
  L.setCsrf = (fn) => { if (L.cfg) L.cfg.csrf = fn; };
  root.LVLog = L;
  // <script src=".../lvlog.js" data-endpoint="/api/clientlog" data-page="cam" data-ver="t251">: starts before the page's own scripts,
  // so their fetches and sockets are seen from the first one
  const me = root.document && document.currentScript;
  if (me && me.dataset && me.dataset.endpoint) L.init({ endpoint: me.dataset.endpoint, page: me.dataset.page || "other", ver: me.dataset.ver || "" });
})(typeof window !== "undefined" ? window : globalThis);
