// SecondLook app shell (docs/UI_REDESIGN.md sections 3, 10 and 12): sign-in, the four destinations, the lifecycle banner on every
// screen, the live events socket, alerts (Urgent full screen, the `a` key), and the actions every view shares.
import { h, icon, $, openModal, clear } from "./lib/dom.js";
import { lifecycle, clock } from "./lib/format.js";
import { applyEvent, emptyModel, unresolved, cameraList, makeThrottle, parseRoute, routeHref, alertView, ackBody, camQs, snoozeBody,
  slotList, liveMutes, muteKey } from "./lib/model.js";
import { createStore, initialState, prefs } from "./store.js";
import { startRouter, go } from "./router.js";
import * as api from "./api.js";
import { eventsSocket } from "./live.js";
import { navBar } from "./components/nav.js";
import { statusBanner, offlineBanner, inlineError } from "./components/status.js";
import { button, segmented } from "./components/controls.js";
import { toast as toastEl, confirmDialog } from "./components/feedback.js";
import { alertPopup } from "./components/alerts.js";

const store = createStore(initialState());
const nowS = () => Date.now() / 1000;
const RUNNING = ["ready", "warming"];
const liveState = () => ((store.get().status || {}).live || {}).state || "stopped";
const liveShouldRun = () => store.get().auth === "in" && RUNNING.includes(liveState());
const announceOk = makeThrottle(15000, 3000);

// ---- device preferences: theme, text size
function applyPrefs() {
  const root = document.documentElement;
  const theme = prefs.get("theme", "system");
  if (theme === "system") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", theme);
  if (prefs.get("text", "normal") === "large") root.setAttribute("data-text", "large"); else root.removeAttribute("data-text");
}
applyPrefs();

// ---- toasts, announcements, dialogs
const toastHost = $("#toasts");
function toast(text, opts = {}) { return toastEl(toastHost, { text, ...opts }); }
function announce(text) {
  if (!announceOk(text, Date.now())) return;
  const el = $("#announce");
  el.textContent = "";
  setTimeout(() => { el.textContent = text; }, 50);
}
async function confirm(opts) { return confirmDialog(opts).present(); }

/** "How long to watch?" then Start (or Wake now). */
function startDialog({ wake = false } = {}) {
  let minutes = prefs.get("runMinutes", 60);
  const titleId = "start-title";
  const dlg = h("dialog.dialog", { aria: { labelledby: titleId } },
    h("h2.dialog__title", { id: titleId, text: wake ? "Wake up and watch" : "Start watching" }),
    h("p", { text: "Watching stops by itself after this time. Alerts begin about 2 minutes after you press Start." }),
    segmented({ label: "How long", value: minutes, onChange: (v) => { minutes = v; },
      options: [30, 60, 120, 240].map((m) => ({ value: m, label: m < 60 ? `${m} min` : `${m / 60} h` })) }),
    h("div.dialog__actions", {},
      button({ label: "Cancel", variant: "secondary", on: () => dlg.close() }),
      button({ label: wake ? "Wake now" : "Start watching", iconName: "play", variant: "primary", on: async () => {
        dlg.close();
        prefs.set("runMinutes", minutes);
        await actions.start(minutes);
      } })));
  openModal(dlg);
  dlg.addEventListener("close", () => dlg.remove(), { once: true });
}

// ---- shared actions
const actions = {
  async refresh() {
    try {
      const s = await api.ctl("status");
      api.setCsrf(s.csrf);
      store.set({ status: s, auth: "in", controlReach: true });
    } catch (e) {
      if (e.status === 401) store.set({ auth: "out" });
      else if (e.status === 0) store.set({ controlReach: false });
    }
  },
  async start(minutes = prefs.get("runMinutes", 60)) {
    try { await api.ctl("start", { minutes }); toast("Starting. Alerts begin when this finishes.", { tone: "ok" }); }
    catch (e) { toast(api.explain(e, "Starting")); }
    actions.refresh();
  },
  async extend(minutes = 30) {
    try { await api.ctl("extend", { minutes }); toast(`Added ${minutes} minutes.`, { tone: "ok" }); }
    catch (e) { toast(api.explain(e, "Adding time")); }
    actions.refresh();
  },
  async stop() {
    const urgent = (store.get().state?.watch || []).length > 0;
    const ok = await confirm({ title: "Stop watching?", confirmLabel: "Stop watching", cancelLabel: "Keep watching",
      body: urgent ? "Nothing is watched until you start again, and no alert is sent. Your rules are kept." : "Your rules are kept for next time." });
    if (!ok) return;
    try { await api.ctl("stop", {}); toast("Stopping. Nothing is billed once it stops."); }
    catch (e) { toast(api.explain(e, "Stopping")); }
    actions.refresh();
  },
  async ack(id) {
    const m = store.get().model;
    const body = ackBody(store.get().deviceName);      // every device sees "<name> is handling it, 03:12"
    if (m) store.set({ model: applyEvent(m, { type: "alert_ack", id, by: body.by || "You", wall: nowS() }) });
    try { await api.live(`alerts/${encodeURIComponent(id)}/ack`, { body }); }
    catch (e) { toast(api.explain(e, "Acknowledging")); }
  },
  async ackAll() {
    const list = unresolved(store.get().model?.alerts || []);
    for (const a of list) await actions.ack(a.id);
    if (list.length) toast(`Acknowledged ${list.length} ${list.length === 1 ? "alert" : "alerts"}.`, { tone: "ok" });
  },
  async rate(id, verdict, note = "") {
    const m = store.get().model;
    if (m) store.set({ model: applyEvent(m, { type: "alert_feedback", id, verdict, note }) });
    try {
      await api.live(`alerts/${encodeURIComponent(id)}/feedback`, { body: note ? { verdict, note } : { verdict } });
      return true;
    } catch (e) { toast(api.explain(e, "Saving the rating")); return false; }
  },
  mute(a, minutes = 10) {
    const mutes = { ...liveMutes(store.get().mutes, Date.now()), [muteKey(a)]: Date.now() + minutes * 60000 };
    prefs.set("mutes", mutes);      // kept on this device across reloads until it runs out
    store.set({ mutes });
    toast(`No sound or pop-up for "${a.rule}" for ${minutes} minutes. It is still listed.`);
  },
  muted(a) { return (store.get().mutes[muteKey(a)] || 0) > Date.now(); },
  /** Pause watching on one camera slot (every rule of it) for `minutes`; 0 resumes (POST cameras/pause). */
  async pauseCamera(slot, minutes = 60) {
    try {
      const r = await api.live("cameras/pause", { body: { cam: slot, minutes } });
      toast(r.paused_until ? `Not watching this camera until ${clock(r.paused_until)}.` : "Watching this camera again.", { tone: "ok" });
    } catch (e) { toast(api.explain(e, "Pausing the camera")); }
    actions.loadSlots();
  },
  /** The level of a rule, kept by the service (POST rules/level); a service without levels keeps it on this device. */
  async setLevel(label, level, cam = store.get().cam) {
    try {
      await api.live(`rules/level?${camQs(cam)}`, { body: { label, level } });
      actions.reloadRules(cam);
      return true;
    } catch (e) {
      if (e.status !== 404 && e.status !== 405) { toast(api.explain(e, "Changing the level")); return false; }
      const levels = { ...store.get().levels, [label]: level };
      prefs.set("levels", levels);
      store.set({ levels });
      return true;
    }
  },
  /** Snooze a rule: "30m", "2h", "tomorrow" or "resume" (POST rules/pause). */
  async snooze(label, choice, cam = store.get().cam) {
    try {
      const r = await api.live(`rules/pause?${camQs(cam)}`, { body: snoozeBody(label, choice, new Date().getTimezoneOffset()) });
      toast(r.paused_until ? `Snoozed until ${clock(r.paused_until)}. Nothing is watched for it until then.` : "Watching it again.", { tone: "ok" });
      actions.reloadRules(cam);
    } catch (e) { toast(api.explain(e, "Snoozing")); }
  },
  /** The rules of a camera slot other than 0 come from state?cam=<slot> (the events socket carries slot 0). */
  async reloadRules(cam = store.get().cam) {
    try {
      const s = await api.live(`state?${camQs(cam)}`);
      if (cam > 0) store.set({ camState: { cam, watch: s.watch || [], faces: s.faces, following: s.following || [] } });
      else onLiveState(s, false);
    } catch (e) { /* the next state message will do */ }
  },
  /** The camera slots (GET cameras): null on a service without a slot list. */
  async loadSlots() {
    try { store.set({ slots: slotList(await api.live("cameras")) }); }
    catch (e) { if (e.status === 404 || e.status === 405) store.set({ slots: null }); }
  },
  async loadState() {
    try { onLiveState(await api.live("state"), true); } catch (e) { /* the socket's state will do */ }
  },
  /** This phone or computer as a camera, inside the app (the live dock). */
  /** Show this camera in the live dock. */
  showCamera(id) { prefs.set("homeCam", String(id)); if (dock) dock.render(); window.scrollTo({ top: 0, behavior: "smooth" }); },
  useThisCamera() { if (dock) dock.useThisCamera(); else toast("Start watching first, then turn on this device's camera."); },
  async loadNotify() {
    try { store.set({ notify: await api.live("notify/settings") }); } catch (e) { if (e.status !== 503 || e.off) store.set({ notify: { off: true } }); }
  },
};

// ---- live state and events
let events = null;
function names() { return store.get().state?.faces?.names || {}; }
function onLiveState(s, withEvents = false) {
  // the events socket's state lacks some /api/state fields (faces, camera names): kept from the last full state
  const patch = { state: { ...(store.get().state || {}), ...s, events: undefined } };
  if (withEvents && Array.isArray(s.events)) {
    let m = store.get().model || emptyModel();
    for (const e of s.events) m = applyEvent(m, e, { names: names(), levels: store.get().levels, now: nowS() });
    patch.model = m;
  }
  store.set(patch);
  if (patch.model) syncUrgent(patch.model);
}
function onLiveEvent(e) {
  const before = store.get().model || emptyModel();
  const m = applyEvent(before, e, { names: names(), levels: store.get().levels, now: nowS() });
  if (m === before) { syncUrgent(m); return; }
  store.set({ model: m });
  syncUrgent(m);
  if (e.type === "alert") {
    const a = m.alerts[0];
    if (!a || actions.muted(a)) return;
    // 5 Dec 2026: the dashboard runs on its own: no full-screen prompt to acknowledge; the alert already went to the connected apps
    const sent = sentTo(store.get().notify);
    if (a.level === "urgent") showUrgent(a);
    else toast(`${a.what}. ${a.camera}, ${clock(a.t)}.${sent ? ` ${sent}` : ""}`, { tone: "neutral" });
    announce(`Alert: ${a.what}`);
    alertSound(a.level);
  } else if (e.type === "plan_error" && !e.quiet) {
    announce(m.planErrors[0].why);
  } else if (e.type === "auto_select") {
    const sel = m.selections[0];
    if (sel.say) { toast(sel.waiting ? sel.say : `${sel.say} The outline shows on the live picture.`, { tone: "ok" }); announce(sel.say); }
  } else if (e.type === "auto_select_ask") {      // "which one?": answered in words (or a picture) unless the composer shows it
    if (!document.querySelector("dialog.composer-sheet[open]")) import("./components/which.js").then((w) => w.openAsk(api, m.asks[0], toast));
    announce(m.asks[0].say);
  } else if (e.type === "routine_missed") {
    toast(`Routine missed: ${m.lastMissed.name}`);
  }
}

let audio = null;
function alertSound(level) {
  if (!prefs.get("sound", true)) return;
  if (prefs.get("vibrate", true) && navigator.vibrate) navigator.vibrate(level === "urgent" ? [400, 200, 400, 200, 400] : 200);
  try {
    audio = audio || new AudioContext();
    const n = level === "urgent" ? 3 : 1;
    for (let i = 0; i < n; i++) {
      const o = audio.createOscillator(), g = audio.createGain(), t0 = audio.currentTime + i * 0.35;
      o.frequency.value = level === "urgent" ? 880 : 660;
      g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(0.2, t0 + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.25);
      o.connect(g).connect(audio.destination); o.start(t0); o.stop(t0 + 0.3);
    }
  } catch (e) { /* no sound until the page was touched */ }
}

let urgentOpen = null, urgentId = null;
/** The Urgent screen closes when its alert is acknowledged anywhere (another device, a message link, a rating of false alarm). */
function syncUrgent(m) {
  if (!urgentOpen || !urgentOpen.open || urgentId == null) return;
  const a = (m.alerts || []).find((x) => String(x.id) === urgentId);
  if (!a || !(a.ack || a.rating === "wrong")) return;
  urgentOpen.close();
  if (a.ack && a.ack.by !== "You") toast(`${a.ack.by === "You" ? "You are" : `${a.ack.by} is`} handling it`, { tone: "neutral" });
}
const APP_NAMES = { ntfy: "ntfy", discord: "Discord", telegram: "Telegram", slack: "Slack", email: "email", webhook: "your webhook",
  sms: "text message", call: "phone call" };
/** "Sent to Discord and ntfy." from the notification settings (the connected apps that get alerts at once); "" when unknown. */
function sentTo(n) {
  const conf = n?.configured || {};
  const names = (n?.settings?.level1 || []).filter((c) => conf[c]).map((c) => APP_NAMES[c] || c);
  if (!names.length) return "";
  return `Sent to ${names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]}.`;
}
function showUrgent(a) {
  if (/^P\d{1,2}$/.test(a.person || "")) store.set({ about: { label: a.person, cam: a.cam || 0, at: Date.now() } });      // "track this person" = them
  if (urgentOpen && urgentOpen.open) urgentOpen.close();
  urgentId = String(a.id);
  const contact = prefs.get("contact", null);
  urgentOpen = alertPopup({ ...a, thumb: a.thumb ? api.liveUrl(a.thumb) : "" },
    { contact: contact && contact.phone ? contact : null, sent: sentTo(store.get().notify), onDismiss: () => actions.ack(a.id) });
  document.body.append(urgentOpen);
}

function startEvents() {
  if (events) return;
  events = eventsSocket({
    shouldRun: liveShouldRun,
    onOpen: () => { store.set({ liveReach: { ok: true, why: "" } }); actions.loadState(); actions.loadNotify(); actions.loadSlots(); },
    onMessage: (m) => {
      if (m.type === "state") { api.liveUp(); onLiveState(m.state); }
      else if (m.type === "event") onLiveEvent(m.event);
      else if (m.type === "cameras") store.set({ state: { ...(store.get().state || {}), cameras: m.cameras } });
      else if (m.type === "transcript") store.set({ transcript: m });
      else if (m.type === "error") toast(m.reason || "The camera could not be changed.");
    },
    onClose: (meaning) => {
      if (meaning === "signedout") store.set({ auth: "out" });
      else store.set({ liveReach: { ok: false, why: meaning } });
      if (meaning === "notrunning" || meaning === "stopping") actions.refresh();
    },
  });
}
function stopEvents() { if (events) { events.stop(); events = null; } }

// ---- the shell
const shell = $("#shell"), main = $("#main"), navSlot = $("#nav-slot"), bannerSlot = $("#banner-slot"), bannerStatus = $("#banner-status");
let lastBanner = "", lastSaid = "";
// the sticky app bar's height (with its banner) for scroll-padding-top: a focused control never hides under it (WCAG 2.4.11)
const appbarEl = document.querySelector(".appbar");
if (appbarEl && typeof ResizeObserver === "function") {
  new ResizeObserver(() => document.documentElement.style.setProperty("--appbar-h", `${Math.ceil(appbarEl.getBoundingClientRect().height)}px`)).observe(appbarEl);
}
function bannerData() {
  const st = store.get();
  const s = st.status;
  const live = (s && s.live) || {};
  const runningButUnreachable = RUNNING.includes(live.state) && live.state === "ready" && !st.liveReach.ok &&
    ["network", "refused", "toomany"].includes(st.liveReach.why);
  const spend = (s && s.spend) || {};
  const perH = Number(spend.per_hour || spend.rate_per_h);
  return lifecycle(s, {
    now: nowS(), cameras: (st.slots ? st.slots.filter((c) => c.connected) : cameraList(st.state, st.camNames)).length, unresolved: unresolved(st.model?.alerts || []).length,
    reachable: st.controlReach && !runningButUnreachable,
    hoursLeft: perH > 0 && spend.left != null ? spend.left / perH : null,
    step: live.state === "warming" ? 2 : 1, steps: 3,
  });
}
function renderBanner() {
  const st = store.get();
  if (st.auth !== "in" || !st.status) return;
  const b = bannerData();
  const warm = st.status.live?.warm;
  const key = JSON.stringify([b.state, b.text, b.action, b.progress, st.online, warm]);
  if (key === lastBanner) return;
  lastBanner = key;
  clear(bannerSlot);
  if (!st.online) bannerSlot.append(offlineBanner({ since: clock(nowS()), onRetry: () => actions.refresh() }));
  const el = statusBanner(b, { onAction: onBannerAction });
  if (warm && b.state === "starting" && warm.total) {
    const p = el.querySelector(".banner__progress .t-small");
    if (p) p.textContent = `Step 2 of 3: getting ready (${warm.done} of ${warm.total})`;
  }
  const running = ["watching", "ending", "starting", "waking"].includes(b.state);
  // the picture can't be reached but the service was watching: Stop still goes through the control service (it costs money)
  const lostButRunning = b.state === "unreachable" && ["starting", "warming", "ready"].includes(st.status.live?.state);
  if ((running && b.state !== "starting" && b.state !== "waking") || lostButRunning) {      // Stop sits beside the primary action, quieter
    const wrap = h("div.cluster.banner__action");
    const primary = el.querySelector(".banner__action");
    if (primary) { primary.classList.remove("banner__action"); primary.replaceWith(wrap); wrap.append(primary); } else el.querySelector(".banner").append(wrap);
    wrap.append(button({ label: "Stop", iconName: "stop", variant: "quiet", on: () => actions.stop() }));
  }
  bannerSlot.append(el);
  document.documentElement.dataset.life = b.state;
  // one persistent live region: written only when the words change (not on every re-draw of the banner)
  const said = `${st.online ? "" : "This device is offline. "}${b.text}`;
  if (said !== lastSaid) { lastSaid = said; bannerStatus.textContent = said; }
}
function onBannerAction(id) {
  if (id === "start") startDialog();
  else if (id === "wake") startDialog({ wake: true });
  else if (id === "extend") actions.extend(30);
  else if (id === "retry") { actions.refresh(); if (events) events.kick(); }
  else if (id === "budget") go(routeHref("settings", "service"));
  else if (id === "setup") location.href = "/app/";
  else if (id === "alerts") { go(routeHref("home")); setTimeout(() => { const f = $(".alert-card .btn--primary"); if (f) f.focus(); }, 300); }
}

let lastNav = "";
function renderNav() {
  const st = store.get();
  const cur = st.route.name === "live" ? "home" : st.route.name;
  const n = unresolved(st.model?.alerts || []).length;
  const key = `${cur}|${n}`;
  if (key === lastNav) return;
  lastNav = key;
  navSlot.replaceChildren(navBar({ current: cur, badges: { home: n }, hrefBase: "#/" }));
}

function overflowMenu() {
  const item = (label, iconName, fn) => h("button.menu__item", { type: "button", on: { click: (e) => { e.target.closest("details").open = false; fn(); } } },
    icon(iconName), h("span", { text: label }));
  const menu = h("details.menu.appbar__menu", {},
    h("summary.btn.btn--icon.btn--quiet", { aria: { label: "More options" }, title: "More options" }, icon("more")),
    h("div.menu__list.menu__list--end", { role: "group", aria: { label: "More options" } },
      item("Stop watching", "stop", () => actions.stop()),
      item("Add a device", "phone", () => go(`${routeHref("settings", "service")}?pair=1`)),
      item("Sign out", "x", () => signOut())));
  document.addEventListener("click", (e) => { if (menu.open && !menu.contains(e.target)) menu.open = false; });
  return menu;
}

async function signOut() {
  const ok = await confirm({ title: "Sign out of this device?", body: "Watching goes on. Sign in again with the access key or a code.",
    confirmLabel: "Sign out", cancelLabel: "Stay signed in", danger: false });
  if (!ok) return;
  try { await api.ctl("logout", {}); } catch (e) { /* signed out anyway */ }
  store.set({ auth: "out" });
}

function loadError() {
  return inlineError({ text: "This screen did not load. Check the connection.", onAction: () => location.reload() });
}

// ---- sign-in (onboarding.js) and the signed-in app
let router = null, poll = 0, statePoll = 0;
async function showSignin() {
  stopEvents();
  clearInterval(poll); poll = 0;
  clearInterval(statePoll); statePoll = 0;
  if (router) router.stop();      // the view's timers (a snapshot every 2 s) end with the session
  if (dock) { dock.stop(); dock = null; $("#live-dock").replaceChildren(); }
  // what the signed-out page must not keep showing or polling with: the service status, the live state and the alerts
  store.set({ status: null, state: null, model: null, tracks: null, slots: null, notify: null, camState: null, liveReach: { ok: false, why: "" } });
  lastBanner = ""; lastSaid = "";
  bannerSlot.replaceChildren();
  bannerStatus.textContent = "";
  shell.hidden = true;
  $("#boot").hidden = true;
  const slot = $("#signin");
  slot.hidden = false;
  const mod = await import("./views/onboarding.js");
  mod.signinScreen(slot, { ctl: api.ctl, setCsrf: api.setCsrf, explain: api.explain, onDone: () => { slot.hidden = true; slot.replaceChildren(); actions.refresh(); } });
}

function showApp() {
  $("#boot").hidden = true;
  $("#signin").hidden = true;
  shell.hidden = false;
  if (!$(".appbar__menu")) $("#appbar-row").append(overflowMenu());
  if (router) router.resume();
  else {
    router = startRouter({
      root: main,
      ctx: { store, api, actions, toast, announce, confirm, go, startDialog, nowS, loadError, events: () => events,
        focusOnRoute: () => routedOnce++ > 0 },
      onRoute: (route) => store.set({ route }),
    });
  }
  if (!poll) poll = setInterval(() => { if (!document.hidden) actions.refresh(); }, 5000);
  // the events socket's state lacks faces and camera_health: the full state now and then keeps them current (People, Picture checks)
  if (!statePoll) statePoll = setInterval(() => { if (!document.hidden && liveShouldRun()) actions.loadState(); }, 30000);
  startEvents();
  if (!dock && !dockLoading) {      // the live dock: on screen beside every page (loaded after the first screen)
    dockLoading = import("./components/dock.js").then((m) => {
      dockLoading = null;
      if (store.get().auth !== "in" || dock) return;
      dock = m.liveDock($("#live-dock"), { store, api, actions, toast, announce, confirm, go, startDialog, nowS, events: () => events });
      followLive(store.get().status?.live?.state);
    }, () => { dockLoading = null; });
  }
}
let routedOnce = 0, dock = null, dockLoading = null;

// ---- inside the Android app (its LVNative bridge, as the old app used it): the shell's foreground notification while the service
// starts, and "SecondLook is ready" as a phone notification. A sign-in hand-back (?open=cam) opens the camera page once it is ready.
const native = () => (window.LVNative && typeof window.LVNative.notify === "function" ? window.LVNative : null);
let nativeWarm = false, lastLive = null;
let pendingOpen = (() => {
  const m = /[?&]open=(cam|dash)\b/.exec(location.search);
  if (m) history.replaceState(null, "", location.pathname + location.hash);
  return m && m[1] === "cam" ? "cam" : null;      // dash: this app is the dashboard
})();
function followLive(s) {
  const n = native(), warm = s === "starting" || s === "warming";
  if (n && warm !== nativeWarm) { nativeWarm = warm; try { n.warming(warm); } catch (e) { /* an older shell */ } }
  if (n && lastLive && lastLive !== "ready" && s === "ready") { try { n.notify("SecondLook is ready", "The live system is up."); } catch (e) { /* ignore */ } }
  lastLive = s;
  // the camera page's place (?open=cam, a phone that signed in to be a camera): this device's camera starts in the app's own dock
  if (pendingOpen === "cam" && s === "ready" && dock) { pendingOpen = null; dock.useThisCamera(); }
  if (lastSeen && lastSeen !== "ready" && s === "ready") toast("Watching is on. Your cameras show live at the top.", { tone: "ok" });
  lastSeen = s;
}
let lastSeen = null;

store.subscribe((st, changed) => {
  if (changed.includes("auth")) {
    if (st.auth === "out") showSignin();
    else if (st.auth === "in") showApp();
  }
  if (changed.includes("status") && st.status) {      // null after sign-out
    const s = st.status.live?.state;
    followLive(s);
    if (RUNNING.includes(s)) { if (events) events.kick(); }
    else {      // not running: the live state is no longer true (cameras, rules shown as current); alerts stay listed
      if (st.liveReach.ok) store.set({ liveReach: { ok: false, why: "notrunning" } });
      if (s !== "starting" && st.state) store.set({ state: null, tracks: null });
    }
  }
  renderBanner();
  renderNav();
}, ["auth", "status", "model", "state", "liveReach", "controlReach", "online", "route", "camNames", "slots"]);

api.setHooks({
  signedOut: () => store.set({ auth: "out" }),
  liveDown: (why) => store.set({ liveReach: { ok: false, why } }),
  liveUp: () => { if (!store.get().liveReach.ok) store.set({ liveReach: { ok: true, why: "" } }); },
  controlReach: (ok) => store.set({ controlReach: ok }),
});

// ---- keyboard: `a` acknowledges the newest unresolved alert (never while typing)
document.addEventListener("keydown", (e) => {
  if (e.key !== "a" || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  const t = e.target;
  if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) || document.querySelector("dialog[open]")) return;
  const list = unresolved(store.get().model?.alerts || []).sort((x, y) => y.t - x.t);
  if (!list.length) return;
  e.preventDefault();
  actions.ack(list[0].id);
  announce(`Acknowledged: ${list[0].what}`);
});
window.addEventListener("online", () => { store.set({ online: true }); actions.refresh(); });
window.addEventListener("offline", () => store.set({ online: false }));
document.addEventListener("visibilitychange", () => { if (!document.hidden && store.get().auth === "in") actions.refresh(); });

// ---- boot: a pairing code in the address (#pair=CODE) signs this device in first
async function boot() {
  const pair = /pair=([A-Za-z0-9_-]{4,32})/.exec(location.hash);
  if (pair) {
    history.replaceState(null, "", "#/home");
    let signedIn = false;
    try { signedIn = (await fetch("/api/c/me", { credentials: "same-origin", cache: "no-store" })).ok; }      // not api.ctl: a 401 here is
    catch (e) { signedIn = false; }                                                                                 // expected, not "signed out"
    if (!signedIn) {      // never retry a code on a device that is already signed in (a used code counts as a wrong one)
      try { const j = await api.ctl("pair/claim", { code: pair[1] }); api.setCsrf(j.csrf); signedIn = true; toast("This device is signed in.", { tone: "ok" }); }
      catch (e) { toast("That code is not right or has expired. Show a new code on the other device."); }
    }
    // the Android app may have saved the address WITH the code: saved clean whatever the claim did (a used code retried at every start
    // would count as a wrong one and lock this phone out of signing in)
    if ((await import("./lib/server.js")).cleanSavedAddress()) return;
  } else if (/[?&]from=/.test(location.search) && (await import("./lib/server.js")).cleanSavedAddress()) {
    return;      // came here from the old address: the Android app saved that mark; saved clean (it reloads)
  }
  await actions.refresh();
  const to = store.get().auth === "in" ? store.get().status?.moved_to : null;      // after a move: this device goes there, signed in
  if (to && await (await import("./lib/server.js")).followMove(to, { api, h, button, prefs, root: $("#boot") })) return;
  if (store.get().auth === "unknown") {      // the control service did not answer: say so, with Try again
    $("#boot").replaceChildren(inlineError({ text: "Can't reach the service. Check the connection.", onAction: () => location.reload() }));
  }
}
export const _test = { store, parseRoute, alertView };
boot();
