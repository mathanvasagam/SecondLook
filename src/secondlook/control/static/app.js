/* SecondLook control app (T226, T247): sign in or join with a code, Get started, Home (off, starting, ready), Progress, Settings.
   No framework, no inline script, no third-party code. Screens and wording: docs/AUDIT_C_T240.md section 3.3 (A to E and H).
   Names shared with lv-control (section 4.1): status fields account.hf_ok, setup.tests.failing, live.warm {done, total, label},
   live.error, live.last_ready_s; the `log` event's data {text, step} (a plain string from an older server); routes POST
   /api/c/extend {minutes}, POST /api/c/pair, POST /api/c/pair/claim {code}; GET /api/c/handoff answers 303 to /app/?open=cam|dash
   when it cannot hand over. T250 (C-66, T241): status field spend {used, left, budget, since} (budget null: none is set, neither in
   Settings nor as LV_BUDGET_USD of the deploy) and POST /api/c/budget {usd, since?}; Setup and Start need a budget. A field or route the server does not have yet is shown as missing, never guessed.
   Stored on the device: a theme and a few flags (localStorage); the page to open after Start (sessionStorage). */
"use strict";
(function () {
  const $ = (id) => document.getElementById(id);
  const API = "/api/c/";
  // ids and labels follow lv-control's Setup lines "setup N/7: ..." (jobs.py SETUP_STEP_IDS); a `step` given as a number is the 1-based position
  const SETUP_STEPS = [["secrets", "saving the secrets"], ["volumes", "creating the storage"], ["restore", "fetching and restoring the models"],
                       ["deploy", "building the images and deploying"], ["tests", "running the tests"], ["cleanup", "stopping the containers"],
                       ["control", "deploying the control app"]];
  const START_STEPS = [["deploy", "deploying if needed"], ["containers", "starting the containers"], ["warm", "loading the models"], ["ready", "checking that it answers"]];
  const ABOUT_S = 214;      // ready time of the 24 Nov session (docs/AUDIT_C_T240.md 2.7), shown until lv-control reports live.last_ready_s
  const PAIR_TTL_S = 120;
  const mkStore = (area) => ({
    get(k) { try { return window[area].getItem("lv." + k); } catch (e) { return null; } },
    set(k, v) { try { window[area].setItem("lv." + k, v); } catch (e) { /* private mode: the choice is not kept */ } },
    del(k) { try { window[area].removeItem("lv." + k); } catch (e) { /* ignore */ } },
  });
  const store = mkStore("localStorage"), session = mkStore("sessionStorage");
  const LOG = window.LVLog || null;      // T251: the client log (lvlog.js); the app runs without it
  let csrf = "", status = null, es = null, prevLive = null, deferredInstall = null, audioCtx = null, openAsked = false, claimCode = "";
  let pushOn = false;      // T251 (C-54): this browser is subscribed to the ready push
  let wasWarm = false, view = "home", progressKind = "setup", poll = 0, pollBusy = false, stopping = false, handing = false;
  const GET_TIMEOUT_MS = 15000;
  let pollErr = false;     // the error card on screen was put there by a failed status poll (a later good poll clears only that one)
  let acting = false;       // a Setup, Start, Stop or Add 30 minutes request is on its way (a second tap is ignored)
  let hfUser = "", pairTimer = 0, pairUntil = 0, endsoonText = "", pairCode = "", qrStream = null, qrTimer = 0;
  const steps = { setup: new Map(), start: new Map() };

  // ---- small helpers
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function button(label, cls, fn) {
    const b = el("button", "btn" + (cls ? " " + cls : ""), label);
    b.type = "button"; b.addEventListener("click", fn);
    return b;
  }
  function show(node, on) { node.classList.toggle("hidden", !on); }
  function money(v) { return typeof v === "number" && isFinite(v) ? "$" + v.toFixed(2) : "-"; }
  function untilMs(u) {
    if (u == null || u === "") return null;
    if (typeof u === "number") return u > 1e12 ? u : u * 1000;
    const t = Date.parse(u);
    return isNaN(t) ? null : t;
  }
  function fmtLeft(ms) {
    if (ms == null) return "-";
    const s = Math.max(0, Math.round(ms / 1000));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    return h ? h + " h " + String(m).padStart(2, "0") + " min" : m + ":" + String(s % 60).padStart(2, "0");
  }
  function fmtDur(s) {
    s = Math.round(s); const m = Math.floor(s / 60);
    return m ? m + " min " + (s % 60) + " s" : s + " s";
  }
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  function dayOf(iso) {      // "2026-11-01T00:00:00+00:00" -> "1 Nov" (the budget's start day, UTC as the server keeps it)
    const t = Date.parse(iso || "");
    if (isNaN(t)) return "";
    const d = new Date(t);
    return d.getUTCDate() + " " + MONTHS[d.getUTCMonth()];
  }
  function clockAt(ms) { const d = new Date(ms); return String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0"); }
  function cap(t) { return t ? t[0].toUpperCase() + t.slice(1) : t; }
  function plural(n, one) { return n + " " + one + (n === 1 ? "" : "s"); }
  function standalone() { return window.matchMedia("(display-mode: standalone)").matches || navigator.standalone === true; }
  const native = () => (window.LVNative && typeof window.LVNative.notify === "function" ? window.LVNative : null);
  const isPhone = () => window.matchMedia("(max-width: 899px)").matches || /Android|iPhone|iPad/i.test(navigator.userAgent || "");

  // ---- API and errors in plain words
  class ApiError extends Error { constructor(status, message, body) { super(message); this.status = status; this.body = body || {}; } }
  async function api(path, body, method, retried) {
    const post = body !== undefined || method === "POST";
    if (post && !csrf && path !== "login") await refreshCsrf();      // T232 (B6): a reloaded page has no token yet
    const headers = { Accept: "application/json" };
    if (post) { headers["Content-Type"] = "application/json"; headers["X-LV-CSRF"] = csrf; }
    let r;
    // a GET that hangs (a half-open link: Wi-Fi to mobile data) is given up after 15 s, so the status poll is not blocked for minutes;
    // a POST is not timed out (Start checks the spend first and may take seconds; it must not look failed while it runs)
    const signal = !post && typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(GET_TIMEOUT_MS) : undefined;
    try {
      r = await fetch(API + path, { method: post ? "POST" : "GET", headers, credentials: "same-origin", cache: "no-store",
                                    body: post ? JSON.stringify(body || {}) : undefined, signal });
    } catch (e) { throw new ApiError(0, "network"); }
    let j = null;
    try { j = await r.json(); } catch (e) { /* no body */ }
    if (r.status === 403 && post && !retried && path !== "login") {      // T232: a stale token: fetch the session's token and try once more
      csrf = "";
      await refreshCsrf();
      if (csrf) return api(path, body, method, true);
    }
    if (!r.ok) throw new ApiError(r.status, (j && (j.detail || j.error || j.message)) || "", j);
    return j || {};
  }
  // T232 (B6): the session's CSRF token (GET /api/c/me). Stop, Start and every other POST need it; a page that was reloaded (the return from
  // the live pages, the APK's Back) had none, so every POST was refused (403) before it reached the job.
  async function refreshCsrf() {
    try { const j = await api("me"); if (j.csrf) csrf = j.csrf; } catch (e) { /* signed out: the POST answers 401 */ }
  }
  function waitText(e) {
    const s = Number(e.body && e.body.retry_after) || 900;
    return "Too many tries. Try again in " + plural(Math.max(1, Math.ceil(s / 60)), "minute") + ".";
  }
  function explain(e) {
    if (e.status === 401) return ["Your session ended. Sign in again.", "Sign in", showSignin];
    if (e.status === 429) return [waitText(e), "OK", clearError];
    if (e.status === 403) return ["This device is not allowed to do that. Sign in again.", "Sign in", showSignin];
    if (e.status === 0) return ["Cannot reach the control service. Check the connection.", "Try again", retry];
    // T250 (C-66): Setup, Start and Add 30 minutes are refused (409) while no budget is set; the answer leads to the budget form
    if (e.status === 409 && /no budget is set/i.test(e.message)) return ["No budget is set. Set a budget in Settings; nothing was started.", "Set a budget", () => goForm("budget-form", "budget-usd")];
    if (e.status >= 500) return ["The control service had a problem" + (e.message ? ": " + e.message.replace(/\.$/, "") : "") + ".", "Try again", retry];
    return [e.message ? cap(e.message).replace(/\.$/, "") + "." : "That did not work.", "OK", clearError];
  }
  function showError(e) {
    const [text, label, fn] = e instanceof ApiError ? explain(e) : [String(e.message || e), "OK", clearError];
    const box = $("error");
    box.textContent = "";
    box.append(el("p", "", text), button(label, "", () => { clearError(); fn(); }));
    show(box, true);
    box.scrollIntoView({ block: "nearest" });
  }
  function clearError() { pollErr = false; show($("error"), false); }
  async function guard(fn) { try { clearError(); return await fn(); } catch (e) { if (e.status === 401) showSignin(); else showError(e); } }
  // one action at a time: a second tap while the first request runs would answer "a start job is running" (409) as an error
  async function act(fn) {
    if (acting) return;
    acting = true;
    try { await guard(fn); } finally { acting = false; }
  }
  // "Try again": a first load that failed never started the poll and the event stream; then the whole start runs again
  function retry() { return poll ? refresh() : boot(); }
  // a route that lv-control does not have yet (T241 adds them): said in plain words, nothing else happens
  async function newRoute(path, body, what) {
    try { return await api(path, body); } catch (e) {
      if (e.status === 404 || e.status === 405) throw new Error(what + " needs a newer control service. Nothing was changed.");
      throw e;
    }
  }

  // ---- screens and routing
  function showSignin() {
    closeEvents(); clearInterval(poll); poll = 0; csrf = ""; status = null;
    show($("loading"), false); show($("shell"), false); $("view-signin").hidden = false;
    if (LOG) LOG.state("screen", "signin");
    $("key").value = ""; $("key").focus();
  }
  function route() {
    const name = (location.hash.replace(/^#\/?/, "") || "home").split("/")[0];
    view = ["home", "settings", "progress"].includes(name) ? name : "home";      // T247: no separate Live view (screen E)
    if (LOG) LOG.state("screen", view);
    for (const v of ["home", "settings", "progress"]) $("view-" + v).hidden = v !== view;
    document.querySelectorAll(".navitem").forEach((a) => {
      if (a.dataset.nav === (view === "progress" ? "home" : view)) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    clearError();
    if (view === "progress") renderProgress();
    if (view === "settings") renderSettings();
    document.title = "SecondLook" + (view === "home" ? "" : " - " + cap(view));
  }
  function go(name) { if (location.hash === "#/" + name) route(); else location.hash = "#/" + name; }
  function goForm(form, input) {
    go("settings");
    setTimeout(() => { try { $(form).scrollIntoView({ block: "start" }); $(input).focus(); } catch (e) { /* ignore */ } }, 0);
  }

  // ---- status
  async function refresh() {
    if (pollBusy) return;
    pollBusy = true;
    // a good poll clears the error card only when a failed poll put it there: the reason a Start or a Stop was refused stays on screen
    try { applyStatus(await api("status")); if (pollErr) clearError(); }
    catch (e) { if (e.status === 401) showSignin(); else if (e.status === 0 && status) { /* keep what we know; the next poll retries */ } else { showError(e); pollErr = true; } }
    finally { pollBusy = false; }
  }
  function applyStatus(s) {
    if (s.csrf) csrf = s.csrf;
    const wasLive = prevLive;
    status = s;
    prevLive = (s.live || {}).state || "stopped";
    if (LOG && prevLive !== wasLive) LOG.state("live", prevLive, { from: wasLive || "" });
    show($("loading"), false); $("view-signin").hidden = true; show($("shell"), true);
    if (wasLive && wasLive !== "ready" && prevLive === "ready") onReady();
    if (wasLive && wasLive !== "stopped" && prevLive === "stopped") session.del("open");      // a Start that ended: nothing opens later
    // stopped from elsewhere (the dashboard's Stop, the time ran out): the old "Ready. ... [Open dashboard]" banner goes
    if (wasLive && wasLive !== "stopped" && prevLive === "stopped" && !stopping) show($("banner"), false);
    if (stopping && prevLive === "stopped") { stopping = false; note("The live system is off. Nothing is billed."); }      // screen H
    const warm = prevLive === "starting" || prevLive === "warming";
    if (native() && warm !== wasWarm) { wasWarm = warm; try { window.LVNative.warming(warm); } catch (e) { /* older shell */ } }      // the foreground notification of the APK
    renderHome(); renderSettingsHeader(); if (view === "progress") renderProgress();
  }
  function parts() {
    const s = status || {}, acc = s.account || {}, setup = s.setup || {}, live = s.live || {};
    return { acc, setup, live, spend: s.spend || {}, verified: !!acc.verified, setupDone: setup.state === "done", setupRun: setup.state === "running",
             ls: live.state || "stopped", tests: setup.tests || {} };
  }
  function hfOk(p) { return p.acc.hf_ok === true || (p.acc.hf_ok === undefined && store.get("hf") === "1") || p.setupDone; }
  function hasBudget(p) { return typeof p.spend.budget === "number"; }      // the status has the budget only for a verified account
  function budgetText(sp) { return money(sp.budget) + (dayOf(sp.since) ? " since " + dayOf(sp.since) : ""); }
  function failing(p) { return Array.isArray(p.tests.failing) ? p.tests.failing : []; }

  // ---- steps (Setup and Start)
  function resetProgress(kind) {
    steps[kind] = new Map((kind === "setup" ? SETUP_STEPS : START_STEPS).map(([id, label]) => [id, { label, s: "pending" }]));
  }
  function stepId(kind, step) {
    if (typeof step === "number") { const e = (kind === "setup" ? SETUP_STEPS : START_STEPS)[step - 1]; return e ? e[0] : "step " + step; }
    return String(step);
  }
  function setStep(kind, id, s, label) {
    if (!steps[kind].size) resetProgress(kind);
    const m = steps[kind], cur = m.get(id) || { label: label || id, s: "pending" };
    cur.s = s; if (label) cur.label = label; m.set(id, cur);
    if (s === "running") {      // a running step finishes the ones before it
      let before = true;
      m.forEach((v, k) => { if (k === id) before = false; else if (before && v.s !== "failed") v.s = "done"; });
    }
  }
  function runningStep(kind) {      // {index, of, label} of the step that runs (or failed), or null
    let i = 0, hit = null;
    steps[kind].forEach((v) => { i++; if (v.s === "running" || v.s === "failed") hit = { index: i, label: v.label, s: v.s }; });
    return hit ? { ...hit, of: steps[kind].size } : null;
  }
  function onLog(d) {
    const text = typeof d === "string" ? d : (d && d.text) || "";
    let step = d && typeof d === "object" ? d.step : undefined, kind = (status && status.job) || (parts().setupRun ? "setup" : "start");
    const m = /^setup (\d+)\/(\d+)/.exec(text);      // an older lv-control: the step is in the line
    if (step == null && m) { step = parseInt(m[1], 10); kind = "setup"; }
    if (kind !== "setup" && kind !== "start") kind = "start";
    addLine(text);
    if (step != null && step !== "") setStep(kind, stepId(kind, step), "running");
    if (view === "home") renderHome();
  }
  function warmLine(p) {
    const w = p.live.warm || {};
    if (w.total > 0) return { pct: Math.round(100 * Math.min(w.done, w.total) / w.total), text: "Step " + w.done + " of " + w.total + (w.label ? ": " + w.label : "") };
    const r = runningStep("start");
    if (r) return { pct: -1, text: "Step " + r.index + " of " + r.of + ": " + r.label };
    return { pct: -1, text: p.ls === "warming" ? "Loading the models" : "Deploying and starting the containers" };
  }
  function aboutText(p) {
    const last = Number(p.live.last_ready_s);
    const est = last > 0 ? last : ABOUT_S;
    return "About " + plural(Math.max(1, Math.round(est / 60)), "minute") + (last > 0 ? " (last time " + fmtDur(last) + ")" : "");
  }

  // ---- Home
  function renderHome() {
    const p = parts(), first = !p.setupDone;
    show($("getstarted"), first); show($("state-card"), !first);
    show($("pair-card"), !first); show($("setup-card"), !first);
    if (first) renderGetStarted(p); else renderState(p);
    const t = p.tests;
    $("setup-text").textContent = p.setupDone ? "Set up done. " + plural(t.passed || 0, "test") + " passed." + (p.setup.last_run ? " Last run " + new Date(untilMs(p.setup.last_run)).toLocaleString() + "." : "") : "";
    $("show-progress").onclick = () => openProgress("setup");
    tickLeft();
    renderInstallBar();
  }
  // screen B: one card, four rows, a tick on each done row
  function renderGetStarted(p) {
    const ol = $("gs-list"); ol.textContent = "";
    const row = (n, title, done, detail, buttons, failed) => {
      const li = el("li"); li.dataset.s = failed ? "failed" : done ? "done" : "todo";
      const mark = el("span", "mark", done ? "✓" : failed ? "!" : String(n)); mark.setAttribute("aria-hidden", "true");
      li.append(mark, el("span", "t", n + "  " + title), el("span", "vh", done ? " done" : failed ? " failed" : " to do"));
      (buttons || []).forEach((b) => li.append(b));
      if (detail) li.append(el("p", "d", detail));
      ol.append(li);
    };
    const hf = hfOk(p), can = p.verified && hf;
    row(1, "Connect your Modal account", p.verified, p.verified ? "Connected to workspace " + (p.acc.workspace || "?") + "." : "",
        p.verified ? [] : [button("Connect", "primary sm", () => goForm("account-form", "token-id"))]);
    row(2, "Add your Hugging Face token", hf, hf ? "Saved" + (hfUser ? " (user " + hfUser + ")." : ".") : "",
        hf ? [] : [button("Add", p.verified ? "primary sm" : "sm", () => goForm("hf-form", "hf-token"))]);
    let detail = "", btns = [], failed = false;
    if (p.setupRun) {
      const r = runningStep("setup");
      detail = r ? "Step " + r.index + " of " + r.of + ": " + r.label : "Running.";
      btns = [button("Show progress", "sm", () => openProgress("setup"))];
    } else if (p.setup.state === "failed") {
      failed = true;
      const names = failing(p), nf = Math.max(t0(p.tests.failed), names.length), r = runningStep("setup");
      if (nf > 0) detail = "Set up failed at step " + (SETUP_STEPS.findIndex((s) => s[0] === "tests") + 1) + ": " + plural(nf, "test") + " failed" + (names.length ? "\n" + names.slice(0, 10).join("\n") : "");
      else detail = "Set up failed" + (r ? " at step " + r.index + " (" + r.label + ")" : "") + ".";
      btns = [button("Show log", "sm", () => openProgress("setup")), button("Try again", "primary sm", doSetup)];
    } else if (can && !hasBudget(p)) {      // T250 (C-66): Setup is refused without a budget; set it here (LV_BUDGET_USD of the deploy counts)
      const b = button("Set up", "sm", doSetup); b.disabled = true;
      btns = [button("Set a budget", "primary sm", () => goForm("budget-form", "budget-usd")), b];
      detail = "Set a budget first: the dollars Setup and Start may spend on your Modal account.";
    } else {
      const b = button("Set up", can ? "primary sm" : "sm", doSetup); b.disabled = !can;
      btns = [b];
      if (!can) detail = "Do 1 and 2 first.";
      else detail = "Budget " + budgetText(p.spend) + ".";
    }
    row(3, "Set up (once; takes several minutes)", false, detail, btns, failed);
    row(4, "Start", false, "Start appears here when setup is done.", []);
  }
  function t0(v) { return typeof v === "number" ? v : 0; }
  function renderState(p) {
    const card = $("state-card"), acts = $("actions"), live = p.live;
    let label = "Off", sub = "", st = "stopped", meter = null, stepText = "", hint = "";
    const list = [];
    const ls = stopping && p.ls !== "stopped" ? "stopping" : p.ls;
    if (ls === "starting" || ls === "warming") {
      label = "Starting"; st = "working"; sub = "Starting. " + aboutText(p) + ".";
      const w = warmLine(p); meter = w.pct; stepText = w.text;
      // T251 (C-54): with Web Push subscribed the notice comes with the app closed too; without push the old line stays
      const autoOpen = session.get("open");
      hint = native() || pushOn ? "You can lock the phone. You get a notification when it is ready." : "Keep this screen open; it chimes when ready.";
      if (!autoOpen) list.push(button("Open " + (liveChoice() === "cam" ? "camera" : "dashboard") + " when ready", "primary", () => {
        session.set("open", liveChoice());
        note("Will open the " + (liveChoice() === "cam" ? "camera page" : "dashboard") + " automatically when ready.");
        renderHome();
      }));
      list.push(button("Stop", "", askStop), button("Show progress", "", () => openProgress("start")));
    } else if (ls === "ready") {
      const until = untilMs(live.until);
      label = "Ready"; st = "ready"; sub = "Ready." + (until ? " Stops by itself at " + clockAt(until) + "." : "");
      const cam = button(isPhone() ? "Use this phone as the camera" : "Use this computer's camera", liveChoice() === "cam" ? "primary big" : "big", () => pickLive("cam"));
      const dash = button("Open the dashboard", liveChoice() === "dash" ? "primary big" : "big", () => pickLive("dash"));
      list.push(...(liveChoice() === "cam" ? [cam, dash] : [dash, cam]), button("Add 30 minutes", "", doExtend), button("Stop", "", askStop));
    } else if (ls === "stopping") {
      label = "Stopping"; st = "working"; sub = "Stopping."; meter = -1;
      // a stop that failed stays "stopping" until the next try (the reaper's, minutes later): the reason and a way to try now
      if (live.error && !stopping) { sub = "Stop did not finish: " + String(live.error).replace(/\.$/, "") + "."; list.push(button("Stop again", "primary", doStop)); }
    } else if (live.error) {      // C-58: a Start that failed says why and what to press
      // T250: some of lv-control's reasons (jobs.py) already end in "Nothing is running."; it is said once
      const why = String(live.error).replace(/\s*Nothing is running\.?\s*$/i, "").replace(/\.$/, "");
      label = "Start failed"; st = "error"; sub = "Start failed: " + why + ". Nothing is running.";
      list.push(button("Try again", "primary big", doStart), button("Show log", "", () => openProgress("start")));
    } else {
      // item 7: a session that idle sleep stopped says so (a camera bridge with --wake-url starts it again on motion)
      sub = live.stop_reason === "idle" ? "Paused by idle sleep: no person or motion was seen. Nothing is billed. A camera bridge wakes it on motion (about 2-3 minutes)."
        : "The live system is off. Nothing is billed.";
      list.push(button("Start", "primary big", doStart));
    }
    card.dataset.state = st;
    $("state-label").textContent = label; $("state-sub").textContent = sub;
    const m = $("warm-meter");
    show(m, meter !== null); m.classList.toggle("indeterminate", meter === -1);
    if (meter !== null && meter >= 0) { $("warm-bar").style.width = meter + "%"; m.setAttribute("aria-valuenow", String(meter)); } else { $("warm-bar").style.width = ""; m.removeAttribute("aria-valuenow"); }
    $("state-step").textContent = stepText; show($("state-step"), !!stepText);
    $("state-hint").textContent = hint; show($("state-hint"), !!hint);
    show($("facts"), p.verified);
    $("f-used").textContent = money(p.spend.used); $("f-credit").textContent = money(p.spend.left);
    const sp = p.spend, bl = $("budget-line");
    bl.textContent = !p.verified ? "" : hasBudget(p) ? "Budget left: " + money(sp.left) + " of " + budgetText(sp) + "." : "Set a budget in Settings.";      // screen C
    show(bl, !!bl.textContent);
    show($("minutes-row"), ls === "stopped");
    // the buttons are replaced only when they change: a rebuild on every poll or log line lost a tap whose button went between press and release
    const key = list.map((b) => b.className + ":" + b.textContent).join("|");
    if (acts.dataset.key !== key || acts.childElementCount !== list.length) { acts.dataset.key = key; acts.textContent = ""; list.forEach((b) => acts.append(b)); }
    if (ls !== "starting" && ls !== "warming" && ls !== "ready") show($("stop-confirm"), false);
    syncPreview(ls);
  }
  // ---- cold start (item 5): a local camera preview while the service starts. Only on a tap ("Show camera preview"), so the camera
  // permission is never asked unasked; nothing leaves the device. The stream stops when the state leaves starting/warming, on a tap,
  // and when the page is hidden.
  let pvStream = null, pvFacing = "user", pvBusy = false, pvState = "stopped";
  const previewWanted = (ls) => ls === "starting" || ls === "warming";
  function stopPreview() {
    if (pvStream) { pvStream.getTracks().forEach((t) => t.stop()); pvStream = null; }
    const v = $("preview-video");
    v.srcObject = null; show(v, false);
    show($("preview-flip"), false); show($("preview-note"), false);
    $("preview-btn").textContent = "Show camera preview";
  }
  async function startPreview() {
    const md = navigator.mediaDevices;
    if (pvBusy) return;
    if (!md || !md.getUserMedia) { note("This browser cannot show a camera preview."); return; }
    pvBusy = true;
    try {
      const s = await md.getUserMedia({ video: { facingMode: pvFacing }, audio: false });
      if (!previewWanted(pvState) || document.hidden) { s.getTracks().forEach((t) => t.stop()); return; }      // ready (or hidden) meanwhile
      stopPreview();
      pvStream = s;
      const v = $("preview-video");
      v.muted = true; v.srcObject = s; show(v, true);
      if (typeof v.play === "function") { const pr = v.play(); if (pr && pr.catch) pr.catch(() => { /* autoplay plays it */ }); }
      show($("preview-flip"), true); show($("preview-note"), true);
      $("preview-btn").textContent = "Hide camera preview";
    } catch (e) {
      note("Camera preview not available: " + (e && e.name === "NotAllowedError" ? "the camera permission was refused." : (e && e.message) || String(e)));
    } finally { pvBusy = false; }
  }
  function flipPreview() {
    pvFacing = pvFacing === "user" ? "environment" : "user";
    if (pvStream) { stopPreview(); startPreview(); }
  }
  function syncPreview(ls) {
    pvState = ls;
    show($("preview-box"), previewWanted(ls));
    if (!previewWanted(ls) && pvStream) stopPreview();
  }
  function tickLeft() {
    const p = parts(), ms = untilMs(p.live.until), left = ms == null ? null : ms - Date.now();
    $("f-left").textContent = ["ready", "warming", "starting"].includes(p.ls) ? fmtLeft(left) : "-";
    // C-62: five minutes before the end
    const soon = p.ls === "ready" && left != null && left > 0 && left <= 300000;
    const text = soon ? "The live system stops in " + plural(Math.max(1, Math.ceil(left / 60000)), "minute") + "." : "";
    if (text === endsoonText) return;
    endsoonText = text;
    const bar = $("endsoon"); bar.textContent = "";
    if (soon) bar.append(el("span", "", text), button("Add 30 minutes", "primary sm", doExtend));
    show(bar, soon);
  }

  // ---- actions
  function unlockAudio() {
    try { audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)(); if (audioCtx.state === "suspended") audioCtx.resume(); } catch (e) { audioCtx = null; }
  }
  async function askNotifications() {
    if (store.get("asked") || !("Notification" in window) || Notification.permission !== "default") return;
    store.set("asked", "1");      // asked once, at the first Start
    try { await Notification.requestPermission(); } catch (e) { /* the banner and the sound still work */ }
  }
  // T251 (C-54): Web Push for the ready notice. The server sends an empty push (no payload); the service worker shows the notice.
  function b64uBytes(s) {
    const b = atob((s + "=".repeat((4 - (s.length % 4)) % 4)).replace(/-/g, "+").replace(/_/g, "/")), a = new Uint8Array(b.length);
    for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i);
    return a;
  }
  function sameKey(buf, want) {
    if (!buf) return false;
    const a = new Uint8Array(buf);
    return a.length === want.length && a.every((x, i) => x === want[i]);
  }
  async function subscribePush() {
    if (native() || !("serviceWorker" in navigator) || !("PushManager" in window) || !("Notification" in window) || Notification.permission !== "granted") return false;
    let key = "";
    try { key = (await api("push/key")).key || ""; } catch (e) { return false; }      // 404: push is not configured on this deploy
    if (!key) return false;
    try {
      const swReady = Promise.race([
        navigator.serviceWorker.ready,
        new Promise((_, rej) => setTimeout(() => rej(new Error("sw timeout")), 5000)),
      ]);
      const want = b64uBytes(key), reg = await swReady;
      let sub = await reg.pushManager.getSubscription();
      if (sub && !sameKey(sub.options && sub.options.applicationServerKey, want)) { await sub.unsubscribe(); sub = null; }      // a new server key
      if (!sub) sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: want });
      const j = sub.toJSON();
      await api("push/subscribe", { endpoint: j.endpoint, keys: j.keys });
      pushOn = true;
    } catch (e) { pushOn = false; }      // refused or unsupported: the chime and the banner still work
    return pushOn;
  }
  function doSetup() { act(async () => { await api("setup", {}); resetProgress("setup"); $("log").textContent = ""; await refresh(); openProgress("setup"); }); }
  function doStart() {
    unlockAudio();
    if (LOG) { LOG.state("start", "pressed"); window.__lvStartT = Date.now(); }
    act(async () => {
      await askNotifications();
      await api("start", { minutes: parseInt($("minutes").value, 10) || 60 });
      await subscribePush();      // T251 (C-54): after Start, when notifications are allowed
      if (!session.get("open")) session.set("open", liveChoice());      // screen E: Start pressed here opens the page by itself
      resetProgress("start"); await refresh();
    });
  }
  function askStop() { show($("stop-confirm"), true); $("stop-yes").focus(); }
  function doStop() {
    show($("stop-confirm"), false);
    if (LOG) LOG.state("stop", "pressed");
    guard(async () => {      // not act(): Stop always goes out, also while another request runs
      await api("stop", {});
      stopping = true; session.del("open"); note("Stopping.");      // screen H: Stop answers at once
      clearTimeout(window.__lvStopTimer);
      window.__lvStopTimer = setTimeout(() => { if (stopping) { stopping = false; renderHome(); } }, 180000);
      renderHome();
      await refresh();
    });
  }
  function doExtend() {
    act(async () => {
      await newRoute("extend", { minutes: 30 }, "Adding time");
      note("Added 30 minutes."); endsoonText = "-"; await refresh();
    });
  }
  function note(text) {
    const b = $("banner"); b.textContent = "";
    b.append(el("span", "", text)); show(b, true);
  }
  function openProgress(kind) { progressKind = kind; go("progress"); renderProgress(); }

  // ---- the hand-over to the live pages (C-57: /app/?open=cam|dash is the one address to keep)
  function liveChoice() { const s = store.get("live"); return s === "cam" || s === "dash" ? s : isPhone() ? "cam" : "dash"; }
  function pickLive(pick) { store.set("live", pick); session.del("handoff_at"); handOver(pick); }
  function handOver(pick) {
    if (handing) return;
    handing = true; session.del("open"); session.set("handoff_at", String(Date.now()));
    location.href = API + "handoff?to=" + pick;
  }
  function offText(pick) {
    return "The live system is off. Press Start; the " + (pick === "cam" ? "camera page" : "dashboard") + " opens by itself when it is ready (" +
           aboutText(parts()).replace(/^About/, "about") + ").";
  }
  function takeOpenParam() {      // ?open=cam|dash, then dropped from the address so a reload does not ask again
    let pick = null;
    try { pick = new URLSearchParams(location.search).get("open"); } catch (e) { pick = null; }
    if (pick !== "cam" && pick !== "dash") return null;
    session.set("open", pick);
    try { history.replaceState(null, "", location.pathname + location.hash); } catch (e) { /* ignore */ }
    return pick;
  }
  function takePairHash() {      // #pair=<code> (C-63): a fragment never reaches a server or a log; dropped at once
    const m = /^#pair=([A-Za-z0-9_-]{4,32})$/.exec(location.hash || "");
    if (!m) return "";
    try { history.replaceState(null, "", location.pathname + location.search); } catch (e) { location.hash = ""; }
    return m[1];
  }
  function afterBoot(asked) {
    const want = session.get("open"), p = parts();
    if (!want || !p.setupDone) return;
    if (p.ls === "ready") {
      const last = Number(session.get("handoff_at") || 0);
      if (Date.now() - last < 10000) {
        session.del("open");
        note("Could not open the live page automatically. Tap Open the dashboard below or restart the service.");
        return;
      }
      handOver(want); return;
    }
    if (asked && p.ls === "stopped") note(offText(want));
    else if (asked) note("Starting. The " + (want === "cam" ? "camera page" : "dashboard") + " opens by itself when it is ready.");
  }

  // ---- Progress
  function renderProgress() {
    const kind = progressKind, p = parts();
    if (!steps[kind].size) resetProgress(kind);
    const m = steps[kind];
    $("progress-head").textContent = kind === "setup" ? "Setup" : "Start";
    if (kind === "setup" && p.setup.state === "done") m.forEach((v) => { v.s = "done"; });
    if (kind === "setup" && p.setup.state === "failed") m.forEach((v) => { if (v.s === "running") v.s = "failed"; });
    if (kind === "start") {      // the state is the truth when a message was missed (a reload, a sleeping phone)
      const order = ["deploy", "containers", "warm", "ready"], at = { starting: 1, warming: 2, ready: 4 }[p.ls];
      if (at !== undefined) order.forEach((id, i) => { const v = m.get(id); if (v && (i < at || (i === at && v.s === "pending"))) v.s = i < at ? "done" : "running"; });
      const w = p.live.warm || {}, v = m.get("warm");
      if (v && w.total > 0) v.label = "loading the models: step " + w.done + " of " + w.total + (w.label ? " (" + w.label + ")" : "");
      if (p.ls === "stopped" && p.live.error) m.forEach((x) => { if (x.s === "running") x.s = "failed"; });
    }
    const ol = $("steps"); ol.textContent = "";
    m.forEach((v) => {
      const li = el("li"); li.dataset.s = v.s;
      const mark = el("span", "mark", v.s === "done" ? "✓" : v.s === "failed" ? "!" : ""); mark.setAttribute("aria-hidden", "true");
      li.append(mark, el("span", "", cap(v.label)), el("span", "vh", " " + v.s));
      ol.append(li);
    });
    const t = p.tests, has = kind === "setup" && (p.setup.state === "done" || p.setup.state === "failed");
    show($("p-tests"), has); $("p-pass").textContent = (t.passed || 0) + " tests passed"; show($("p-fail"), (t.failed || 0) > 0); $("p-fail").textContent = (t.failed || 0) + " failed";
    const ft = failing(p);
    show($("p-failed"), has && ft.length > 0); $("p-failed").textContent = ft.slice(0, 20).join("\n");
  }
  function addLine(text) {
    const log = $("log"), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
    log.textContent += (log.textContent ? "\n" : "") + String(text).slice(0, 500);
    if (log.textContent.length > 20000) log.textContent = log.textContent.slice(-16000);
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
  function openEvents() {
    closeEvents();
    if (!window.EventSource) return;
    es = new EventSource(API + "events");
    es.onmessage = (m) => {      // the mock's unnamed messages
      let e; try { e = JSON.parse(m.data); } catch (x) { return; }
      if (e.type === "line") onLog({ text: e.text, step: e.step });
      else if (e.type === "step") setStep(progressKind, e.id, e.state, e.label);
      else if (e.type === "state" && e.status) applyStatus({ ...status, ...e.status });
      else if (e.type === "ready") refresh();
      if (view === "progress") renderProgress();
    };
    // T232: lv-control names its events (event: log | state | ready | job, server.py); onmessage gets only unnamed ones (the mock's)
    const named = (type, fn) => es.addEventListener(type, (m) => {
      let d; try { d = JSON.parse(m.data); } catch (x) { return; }
      fn(d);
      if (view === "progress") renderProgress();
    });
    named("log", onLog);      // C-56: {text, step} marks the step that runs
    // a new stream first replays the stored events (up to 500, older sessions too): an old "ready" applied as news fired the ready
    // chime, the notification and the hand-over to a system that is off. A state event only asks for the status, which is the truth.
    named("state", (d) => { if (status && d && (d.live || d.setup)) refresh(); });
    named("ready", () => refresh());
    named("job", () => refresh());
    es.onerror = () => { if (csrf && !document.hidden) refresh(); };
  }
  function closeEvents() { if (es) { es.close(); es = null; } }

  // ---- Ready: hand-over, or banner, vibration, sound, notification
  function beep() {
    if (!audioCtx) return;
    try {
      [660, 880].forEach((f, i) => {
        const o = audioCtx.createOscillator(), g = audioCtx.createGain(), t = audioCtx.currentTime + i * 0.22;
        o.frequency.value = f; g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.25, t + 0.03); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
        o.connect(g); g.connect(audioCtx.destination); o.start(t); o.stop(t + 0.22);
      });
    } catch (e) { /* no sound */ }
  }
  function onReady() {
    if (LOG) { LOG.state("ready", true); if (window.__lvStartT) { LOG.timing("time_to_ready", Date.now() - window.__lvStartT); window.__lvStartT = 0; } }
    if (navigator.vibrate) navigator.vibrate([200, 100, 200]);
    beep();
    const title = "SecondLook is ready", text = "The live system is up.";
    if (native()) { try { window.LVNative.notify(title, text); } catch (e) { /* ignore */ } }
    else if ("Notification" in window && Notification.permission === "granted" && document.hidden) {
      const opts = { body: text, icon: "icons/icon-192.png", tag: "lv-ready", requireInteraction: true };
      if (navigator.serviceWorker && navigator.serviceWorker.ready) navigator.serviceWorker.ready.then((r) => r.showNotification(title, opts)).catch(() => new Notification(title, opts));
      else new Notification(title, opts);
    }
    const want = session.get("open");
    if (want) { handOver(want); return; }      // screen E: Start was pressed on this device
    note("Ready. The live system is up.");
    const pick = liveChoice();
    $("banner").append(button(pick === "cam" ? "Open camera" : "Open dashboard", "primary sm", () => handOver(pick)));
  }

  // ---- Add a device (C-63)
  function doPair() {
    guard(async () => {
      const j = await newRoute("pair", {}, "Adding a device");
      const code = String(j.code || "");
      if (!code) throw new Error("The control service gave no code. Try again.");
      const exp = untilMs(j.expires);
      pairUntil = typeof j.expires_in === "number" ? Date.now() + j.expires_in * 1000 : exp || Date.now() + PAIR_TTL_S * 1000;
      pairCode = code;
      const link = location.origin + "/app/#pair=" + encodeURIComponent(code);
      try { window.LVQR.draw($("pair-qr"), link, 6); } catch (e) { /* the code as text still works */ }
      $("pair-code-text").textContent = code;
      $("pair-text").textContent = "Scan with the other device's camera. It opens already signed in. The code works once, for 2 minutes.";
      show($("pair-box"), true); $("pair-btn").textContent = "Show a new code";
      clearInterval(pairTimer); pairTimer = setInterval(tickPair, 1000); tickPair();
    });
  }
  function tickPair() {
    const left = pairUntil - Date.now();
    if (left > 0) { $("pair-left").textContent = "Works for " + fmtLeft(left) + " more."; return; }
    clearInterval(pairTimer); pairCode = "";
    show($("pair-box"), false); $("pair-code-text").textContent = "";
    $("pair-text").textContent = "The code has expired.";
  }
  async function claim(code) {
    const err = $("claim-error"); show(err, false);
    try {
      const j = await api("pair/claim", { code: code.trim() });
      csrf = j.csrf || csrf; $("claim-code").value = ""; await boot();
    } catch (e) {
      err.textContent = e.status === 429 ? waitText(e) : e.status === 0 ? "Cannot reach the control service. Check the connection."
        : "That code is not right or has expired. Show a new code on the other device.";
      show($("claim-form"), true); show(err, true);
    }
  }
  function stopQrScan() {
    clearInterval(qrTimer); qrTimer = 0;
    if (qrStream) {
      try { qrStream.getTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ }
      qrStream = null;
    }
    const v = $("qr-video"); if (v) v.srcObject = null;
    const box = $("qr-scan-box"); if (box) show(box, false);
    const btn = $("scan-qr-btn"); if (btn) btn.disabled = false;
  }
  function parseScannedQr(raw) {
    const s = String(raw || "").trim();
    if (!s) return null;
    if (/^[A-Z0-9]{4,16}$/i.test(s)) return { kind: "code", code: s.toUpperCase() };
    let u;
    try { u = new URL(s); } catch (e) { return null; }
    if (u.origin === location.origin) {
      const m = (u.hash || "").match(/pair=([A-Z0-9_-]{4,32})/i);
      if (m) return { kind: "code", code: decodeURIComponent(m[1]) };
    }
    if (u.protocol === "https:" && /^\/pair$/i.test(u.pathname) && /^#[A-Z0-9]{6,16}$/i.test(u.hash || "")) {
      const host = location.hostname.toLowerCase(), target = u.hostname.toLowerCase();
      const i = host.indexOf("--"), prefix = host.endsWith(".modal.run") && i > 0 ? host.slice(0, i + 2) : "";
      const sameWs = prefix && target.startsWith(prefix) && target.endsWith(".modal.run");
      if (u.origin === location.origin || sameWs) return { kind: "redirect", url: u.href };
    }
    return null;
  }
  async function startQrScan() {
    const err = $("claim-error"), btn = $("scan-qr-btn"), box = $("qr-scan-box"), video = $("qr-video");
    show(err, false);
    if (typeof window.BarcodeDetector !== "function" || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      err.textContent = "Camera QR scan is not supported in this browser. Scan with your phone's camera app or type the code below.";
      show(err, true); return;
    }
    stopQrScan(); btn.disabled = true;
    try {
      qrStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } }, audio: false });
      video.srcObject = qrStream; await video.play();
      show(box, true);
      const det = new window.BarcodeDetector({ formats: ["qr_code"] });
      let busy = false;
      qrTimer = setInterval(async () => {
        if (!qrStream || busy || video.readyState < 2) return;
        busy = true;
        try {
          const hit = (await det.detect(video))[0];
          if (hit && hit.rawValue) {
            stopQrScan();
            const res = parseScannedQr(hit.rawValue);
            if (!res) { err.textContent = "That QR code is not a SecondLook sign-in code."; show(err, true); return; }
            if (res.kind === "code") { $("claim-code").value = res.code; await claim(res.code); }
            else location.href = res.url;
          }
        } catch (e) { /* frame decode skipped */ } finally { busy = false; }
      }, 250);
    } catch (e) {
      stopQrScan();
      err.textContent = "Could not open the camera. Allow camera access or type the code below.";
      show(err, true);
    }
  }

  // ---- Settings
  function renderSettingsHeader() {
    const p = parts();
    $("s-account").textContent = p.verified ? "Connected to workspace " + (p.acc.workspace || "?") + (p.acc.environment ? ", environment " + p.acc.environment : "") + (p.acc.token_hint ? ", token ending " + p.acc.token_hint + "." : ".") + " Enter a new token to switch." : "Not connected. Create a token in Modal, Settings, API Tokens.";
    $("s-budget").textContent = hasBudget(p) ? "Budget " + budgetText(p.spend) + (typeof p.spend.used === "number" ? ", " + money(p.spend.used) + " spent." : ".") + " Enter a new amount to change it."
      : p.verified ? "No budget is set. Setup and Start need one: the dollars they may spend on your Modal account."
      : "Setup and Start need a budget: the dollars they may spend on your Modal account.";
    $("s-idle").textContent = idleText(idleMin());
    $("s-hf").textContent = hfOk(p) ? "Saved" + (hfUser ? " (user " + hfUser + ")" : "") + ". Enter a new token to replace it." : "A token with write access to your private dataset.";
  }
  // item 7: idle sleep (GET in the status as idle_sleep {minutes}; POST /api/c/idle {minutes}, 0 = off)
  function idleMin() { const n = ((status || {}).idle_sleep || {}).minutes; return typeof n === "number" ? n : 0; }
  function idleText(n) { return n > 0 ? "On: the live system stops after " + n + " minutes with no person or motion." : "Off. The live system runs for the minutes chosen at Start."; }
  function renderSettings() {
    renderSettingsHeader();
    $("idle-min").value = String(idleMin());
    $("theme").value = store.get("theme") || "auto";
    const supported = "Notification" in window || !!native();
    const perm = native() ? "granted" : supported ? Notification.permission : "unsupported";
    $("notif-btn").disabled = perm !== "default";
    $("notif-btn").textContent = perm === "granted" ? "Notifications are on" : "Turn on notifications";
    $("notif-text").textContent = perm === "denied" ? "Notifications are blocked. Allow them in the browser or phone settings." : perm === "unsupported" ? "This browser cannot show notifications. The banner and sound still work." : "You are told here, with sound and vibration, when the live system is ready.";
    show($("install-btn"), !!deferredInstall && !standalone());
  }
  function applyTheme(t) {
    if (t === "dark" || t === "light") document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
    const meta = document.querySelector('meta[name="theme-color"]');
    const light = t === "light" || (t !== "dark" && window.matchMedia("(prefers-color-scheme: light)").matches);
    if (meta) meta.content = light ? "#f3f5f8" : "#0b0d10";
  }
  function renderInstallBar() {
    const bar = $("installbar"); bar.textContent = "";
    if (standalone() || store.get("noinstall")) { show(bar, false); return; }
    const ios = /iphone|ipad|ipod/i.test(navigator.userAgent || "") || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
    let msg = null, act = null;
    if (deferredInstall) { msg = "Install SecondLook as an app."; act = button("Install", "primary sm", doInstall); }
    else if (ios) msg = "To install: tap the Share button, then Add to Home Screen.";
    if (!msg) { show(bar, false); return; }
    bar.append(el("span", "", msg)); if (act) bar.append(act);
    bar.append(button("Not now", "sm", () => { store.set("noinstall", "1"); show(bar, false); })); show(bar, true);
  }
  async function doInstall() {
    if (!deferredInstall) return;
    deferredInstall.prompt();
    try { await deferredInstall.userChoice; } catch (e) { /* closed */ }
    deferredInstall = null; renderInstallBar(); renderSettings();
  }
  async function showAudit() {
    const j = await api("audit"), list = Array.isArray(j) ? j : j.entries || [], ul = $("audit");
    ul.textContent = "";
    if (!list.length) ul.append(el("li", "", "Nothing recorded yet."));
    list.slice(0, 100).forEach((a) => {
      const li = el("li"), when = a.t || a.time || a.when || "";
      li.append(el("span", "when num", when ? new Date(typeof when === "number" && when < 1e12 ? when * 1000 : when).toLocaleString() : ""),
                el("span", "", [a.who, a.what || a.action, a.result].filter(Boolean).join(" - ")));
      ul.append(li);
    });
  }

  // ---- wiring
  function wire() {
    $("signin-form").addEventListener("submit", async (ev) => {
      ev.preventDefault(); stopQrScan();
      const err = $("signin-error"), btn = $("signin-btn"); show(err, false); btn.disabled = true;
      try { const j = await api("login", { key: $("key").value }); csrf = j.csrf || csrf; $("key").value = ""; await boot(); }
      catch (e) {
        const n = e.body && e.body.tries_left, left = typeof n === "number" ? " " + n + (n === 1 ? " try" : " tries") + " left." : "";
        err.textContent = e.status === 401 ? "That key is not right." + left : e.status === 429 ? waitText(e) : e.status === 0 ? "Cannot reach the control service. Check the connection." : "Sign in failed" + (e.message ? ": " + e.message : ".");
        show(err, true);
      } finally { btn.disabled = false; }
    });
    $("pair-link").addEventListener("click", () => { show($("claim-form"), true); $("claim-code").focus(); });
    $("scan-qr-btn").addEventListener("click", startQrScan);
    $("qr-stop-btn").addEventListener("click", stopQrScan);
    $("claim-form").addEventListener("submit", (ev) => { ev.preventDefault(); claim($("claim-code").value); });
    $("account-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      guard(async () => {
        const b = $("account-save"); b.disabled = true;
        const envName = $("token-env") ? $("token-env").value.trim() : "";      // T302: the target Modal environment (empty: the default)
        try { await api("account", { token_id: $("token-id").value.trim(), token_secret: $("token-secret").value.trim(), ...(envName ? { environment: envName } : {}) }); } finally { b.disabled = false; }
        $("token-id").value = ""; $("token-secret").value = ""; if ($("token-env")) $("token-env").value = ""; await refresh();
        if (!parts().setupDone) go("home");      // C-64: back to the Get started card
      });
    });
    $("hf-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      guard(async () => {
        const b = $("hf-save"); b.disabled = true;
        let j;
        try { j = await api("hf", { token: $("hf-token").value.trim() }); } finally { b.disabled = false; }
        $("hf-token").value = ""; store.set("hf", "1"); hfUser = String((j && j.user) || "");
        await refresh();
        if (!parts().setupDone) go("home"); else note("Saved" + (hfUser ? " (user " + hfUser + ")." : "."));
      });
    });
    $("budget-form").addEventListener("submit", (ev) => {      // T250 (C-66): T241's POST /api/c/budget {usd, since}
      ev.preventDefault();
      guard(async () => {
        const usd = Number(String($("budget-usd").value).trim().replace(/^\$/, "")), since = String($("budget-since").value || "").trim();
        if (!$("budget-usd").value || !isFinite(usd)) throw new Error("Enter the budget in dollars, for example 50.");
        const b = $("budget-save"); b.disabled = true;
        let j;
        try { j = await newRoute("budget", since ? { usd, since } : { usd }, "Setting a budget"); } finally { b.disabled = false; }
        $("budget-usd").value = ""; $("budget-since").value = "";
        await refresh();
        if (!parts().setupDone) go("home"); else note("Budget saved: " + budgetText({ budget: (j.budget || {}).usd, since: (j.budget || {}).since }) + ".");
      });
    });
    $("idle-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      guard(async () => {
        const minutes = Number($("idle-min").value) || 0, b = $("idle-save"); b.disabled = true;
        try { await newRoute("idle", { minutes }, "Idle sleep"); } finally { b.disabled = false; }
        await refresh(); note(minutes > 0 ? "Idle sleep is on: " + minutes + " minutes." : "Idle sleep is off.");
      });
    });
    $("theme").addEventListener("change", () => { store.set("theme", $("theme").value); applyTheme($("theme").value); });
    $("notif-btn").addEventListener("click", async () => { try { await Notification.requestPermission(); } catch (e) { /* ignore */ } store.set("asked", "1"); renderSettings(); });
    $("install-btn").addEventListener("click", doInstall);
    $("logout").addEventListener("click", () => guard(async () => { await api("logout", {}); showSignin(); }));
    $("logout-all").addEventListener("click", () => { show($("confirm-all"), true); $("confirm-all-yes").focus(); });
    $("confirm-all-no").addEventListener("click", () => show($("confirm-all"), false));
    $("confirm-all-yes").addEventListener("click", () => guard(async () => { await api("logout_all", {}); show($("confirm-all"), false); showSignin(); }));
    $("audit-btn").addEventListener("click", () => guard(showAudit));
    $("progress-back").addEventListener("click", () => go("home"));
    $("stop-yes").addEventListener("click", doStop);
    $("stop-no").addEventListener("click", () => show($("stop-confirm"), false));
    $("preview-btn").addEventListener("click", () => (pvStream ? stopPreview() : startPreview()));
    $("preview-flip").addEventListener("click", flipPreview);
    document.addEventListener("visibilitychange", () => { if (document.hidden) stopPreview(); });
    window.addEventListener("pagehide", stopPreview);
    $("pair-btn").addEventListener("click", doPair);
    if (LOG) { LOG.setCsrf(() => csrf); LOG.reportButton($("report-btn"), $("report-msg")); }      // T251
    window.addEventListener("hashchange", route);
    window.addEventListener("beforeinstallprompt", (ev) => { ev.preventDefault(); deferredInstall = ev; renderInstallBar(); if (view === "settings") renderSettings(); });
    window.addEventListener("appinstalled", () => { deferredInstall = null; renderInstallBar(); });
    document.addEventListener("visibilitychange", () => { if (!document.hidden && csrf) refresh(); });
    window.addEventListener("focus", () => { if (csrf) refresh(); });
    window.addEventListener("online", () => { if (csrf) refresh(); });
    setInterval(() => { if (status) tickLeft(); }, 1000);
    if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
      navigator.serviceWorker.register("sw.js").catch(() => { /* the app works without it */ });
    }
  }

  async function boot() {
    try {
      const s = await api("status"); stopQrScan(); csrf = s.csrf || csrf;
      if (!csrf) await refreshCsrf();      // T232: an lv-control whose status has no token
      applyStatus(s); route(); openEvents();
      clearInterval(poll); poll = setInterval(() => { if (!document.hidden) refresh(); }, 2000);
      afterBoot(openAsked); openAsked = false;
    } catch (e) {
      if (e.status === 401) { showSignin(); if (claimCode) { const c = claimCode; claimCode = ""; await claim(c); } }
      else { show($("loading"), false); show($("shell"), true); route(); showError(e); }
    }
  }
  applyTheme(store.get("theme") || "auto");
  wire();
  openAsked = !!takeOpenParam();
  claimCode = takePairHash();
  boot();
})();
