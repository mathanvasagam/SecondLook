// T251: drives src/secondlook/watch/static/lvlog.js in node with fake timers, storage, fetch and sendBeacon (tests/unit/test_lvlog_t251.py).
"use strict";
const fs = require("fs");
const vm = require("vm");
const SRC = fs.readFileSync(process.argv[2], "utf8");

function makeWorld(storage) {
  const w = { now: 1_000_000, timers: [], nextId: 1, fetches: [], beacons: [], listeners: {}, docListeners: {}, status: 200 };
  const ctx = {
    console, JSON, Math, Object, Array, String, Number, Promise, Error, TypeError, RegExp, Uint8Array, isFinite,
    Date: { now: () => w.now },
    setTimeout: (fn, ms) => { const id = w.nextId++; w.timers.push({ id, at: w.now + (ms || 0), fn }); return id; },
    clearTimeout: (id) => { w.timers = w.timers.filter((t) => t.id !== id); },
    setInterval: (fn, ms) => { const id = w.nextId++; const t = { id, at: w.now + ms, fn, every: ms }; w.timers.push(t); return id; },
    clearInterval: (id) => { w.timers = w.timers.filter((t) => t.id !== id); },
    localStorage: { getItem: (k) => (k in storage ? storage[k] : null), setItem: (k, v) => { storage[k] = String(v); } },
    navigator: { userAgent: "node-test", sendBeacon: (url, blob) => { w.beacons.push({ url, blob }); return true; }, connection: { effectiveType: "4g" } },
    screen: { width: 412, height: 915 }, devicePixelRatio: 2.6,
    location: { href: "https://lv--x.modal.run/cam?k=SECRET#frag" },
    crypto: require("crypto").webcrypto,
    Blob: class { constructor(parts, o) { this.text = parts.join(""); this.type = o && o.type; } },
    document: { visibilityState: "visible", currentScript: null,
                addEventListener: (n, f) => { (w.docListeners[n] = w.docListeners[n] || []).push(f); } },
    addEventListener: (n, f) => { (w.listeners[n] = w.listeners[n] || []).push(f); },
    WebSocket: function FakeWS(url) { this.url = url; this.l = {}; this.addEventListener = (n, f) => { (this.l[n] = this.l[n] || []).push(f); }; this.send = () => {}; },
  };
  ctx.fetch = async (url, init) => {
    w.fetches.push({ url, init, at: w.now });
    if (w.fail) throw new TypeError("Failed to fetch");
    return { ok: w.status < 400, status: w.status };
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(SRC, ctx);
  w.ctx = ctx;
  w.L = ctx.LVLog;
  w.flush = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r)); };
  w.advance = async (ms) => {
    const end = w.now + ms;
    for (;;) {
      w.timers.sort((a, b) => a.at - b.at);
      const t = w.timers[0];
      if (!t || t.at > end) break;
      w.now = t.at;
      if (t.every) t.at += t.every; else w.timers.shift();
      t.fn();
      await w.flush();
    }
    w.now = end;
  };
  return w;
}

(async () => {
  const out = {};
  const storage = {};
  const w = makeWorld(storage);
  const L = w.L;
  L.init({ endpoint: "/api/clientlog", page: "cam", ver: "t251" });
  out.device_ok = /^[0-9a-f]{16}$/.test(L.device);
  out.device_entry = L.buf.find((e) => e.k === "device");

  // redaction
  const T = L._t;
  out.redacted = T.redactObj({ token: "T", api_key: "K", session_id: "S", password: "P", code: 4401, cookie: "C", csrf: "X", image: "I",
                               url: "https://u:p@h.run/a/b?k=SECRET#frag", text: "watch P1 for drinking", msg: "y ".repeat(400) }, 0);
  out.instr = L.instr("instruction", "Tell me when someone drinks");
  out.report_instr_note = null;

  // the cap: the oldest goes
  for (let i = 0; i < 2500; i++) L.state("n", i);
  out.buf_len = L.buf.length;
  out.oldest_value = L.buf[0].value;

  // the cost of one entry (real time)
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < 2000; i++) L.state("cost", i, { a: 1, b: "two" });
  out.ms_per_entry = Number(process.hrtime.bigint() - t0) / 1e6 / 2000;

  // batching: the first upload 10 s after init, then no more often than every 10 s; at most 300 entries each
  await w.advance(9000);
  out.fetch_before_10s = w.fetches.length;
  await w.advance(60000);
  const ups = w.fetches.filter((f) => f.url === "/api/clientlog");
  out.uploads = ups.length;
  out.min_gap_ms = Math.min(...ups.slice(1).map((f, i) => f.at - ups[i].at));
  out.max_batch = Math.max(...ups.map((f) => JSON.parse(f.init.body).entries.length));
  out.body_keys = Object.keys(JSON.parse(ups[0].init.body)).sort();
  out.pending_after = T.pending().length;

  // an error goes up within 2 s
  for (let i = 0; i < 1000; i++) L.state("backlog", i);      // a backlog: the error must not wait behind it
  await w.advance(1000);
  const tErr = w.now;
  L.error("test", new Error("boom"));
  await w.advance(10000);
  const carrying = w.fetches.filter((f) => JSON.parse(f.init.body).entries.some((e) => e.k === "err" && e.msg === "boom"));
  out.error_delay_ms = carrying.length ? carrying[0].at - tErr : null;
  out.error_sent_once = carrying.length === 1;

  // a failed fetch of the page is logged with its URL stripped
  try { await w.ctx.fetch("https://h.run/api/state?k=SECRET", {}); } catch (e) { /* none */ }
  w.fail = true;
  try { await w.ctx.fetch("https://h.run/api/x?token=T#f", { method: "POST" }); } catch (e) { out.fetch_rethrown = e.name; }
  w.fail = false;
  out.fetch_entry = L.buf.filter((e) => e.k === "fetch").pop();

  // sendBeacon when the page is hidden; the CSRF token (control app) goes in the body
  L.setCsrf(() => "csrf-tok");
  L.state("x", 1);
  w.ctx.document.visibilityState = "hidden";
  for (const f of w.docListeners.visibilitychange) f();
  out.beacons = w.beacons.length;
  const bb = JSON.parse(w.beacons[0].blob.text);
  out.beacon_has_csrf = bb.csrf === "csrf-tok";
  out.beacon_entries = bb.entries.length;
  out.beacon_marked = L.buf.filter((e) => e.u && bb.entries.some((b) => b.s === e.s)).length === bb.entries.length;
  out.beacon_no_u = bb.entries.every((e) => !("u" in e));

  // report: a marked entry and an upload at once (no 10 s wait); an instruction as a note is hashed
  const n1 = w.fetches.length;
  const p = L.report("watch P2 for sitting");
  await w.flush();
  out.report_ok = await p;
  out.report_upload = w.fetches.length - n1;
  const rep = JSON.parse(w.fetches[w.fetches.length - 1].init.body).entries.find((e) => e.k === "report");
  out.report_entry = rep;
  L.report("the picture froze");
  await w.flush();
  out.report_plain = L.buf.filter((e) => e.k === "report").pop().note;

  // a 401 stops the uploads for a minute
  w.status = 401;
  L.error("x", new Error("y"));
  await w.advance(2100);
  const n2 = w.fetches.length;
  L.error("x", new Error("z"));
  await w.advance(30000);
  out.after_401 = w.fetches.length - n2;
  w.status = 200;

  // native (APK) calls
  L.native("ERROR", "Uncaught TypeError at https://h.run/app/app.js?v=1", "https://h.run/app/app.js?v=1", 12);
  out.native = L.buf.filter((e) => e.k === "native").pop();
  L.crash("anr", "main thread blocked");
  out.crash_saved = JSON.parse(storage.lv_log_buf).some((e) => e.k === "anr");

  // a reload keeps the buffer (localStorage)
  T.save();
  const w2 = makeWorld(storage);
  out.restored = w2.L.buf.length;
  out.restored_sent = w2.L.buf.some((e) => e.u) && w2.L._t.pending().every((e) => !e.u);
  process.stdout.write(JSON.stringify(out));
})().catch((e) => { process.stdout.write(JSON.stringify({ error: String(e && e.stack || e) })); });
