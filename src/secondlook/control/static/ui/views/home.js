// Home (section 3): the first-run checklist while something is missing, unresolved alerts pinned (Urgent first, Acknowledge all),
// camera tiles with a picture badge (a snapshot every 2 s while the tile is visible) and Watching / Paused, and the ask bar: a
// question shows its answer here, an instruction opens the confirm card of the composer.
import { h, nextId, clear } from "../lib/dom.js";
import { clock } from "../lib/format.js";
import { unresolved, cameraList, firstRun, urgentRules, camQs } from "../lib/model.js";
import { alertCard } from "../components/alerts.js";
import { cameraTile } from "../components/camera.js";
import { button } from "../components/controls.js";
import { emptyState } from "../components/feedback.js";
import { firstRunCard, addCameraOptions } from "./onboarding.js";
import { prefs } from "../store.js";

const SNAP_MS = 2000;

export function mount(root, ctx) {
  const { store, api, actions } = ctx;
  const ids = { alerts: nextId("h-alerts"), cams: nextId("h-cams"), ask: nextId("h-ask") };
  const setupBox = h("div");
  const warnBox = h("div");
  const alertsBox = h("section.section", { aria: { labelledby: ids.alerts } });
  const camsBox = h("section.section", { aria: { labelledby: ids.cams } });
  root.append(h("h1.visually-hidden", { text: "Home" }), setupBox, warnBox, alertsBox, camsBox);

  const running = () => ["ready", "warming"].includes(store.get().status?.live?.state);
  const ready = () => store.get().status?.live?.state === "ready";

  // ---- first run
  let lastSetup = "";
  function renderSetup() {
    const st = store.get();
    const fr = firstRun({ state: st.state, notify: st.notify && !st.notify.off ? st.notify : null });
    const known = st.state != null;
    const on = ["ready", "warming", "starting"].includes(st.status?.live?.state);
    if (known && fr.done) prefs.set("setupDone", true);
    const key = JSON.stringify([fr, on, known]);
    if (key === lastSetup) return;
    lastSetup = key;
    clear(setupBox);
    // while not watching the page cannot tell what is set up: the checklist shows only until it was once complete on this device
    if ((known && !fr.done) || (!known && !prefs.get("setupDone", false))) {
      const until = st.status?.live?.until ? clock(st.status.live.until) : "";
      setupBox.append(firstRunCard(ctx, known ? fr : { camera: false, rule: false, recipient: false }, { running: on, until }));
    }
  }

  // ---- idle sleep with an Urgent rule: watching can stop by itself
  function renderWarn() {
    const st = store.get();
    const idle = st.status?.idle_sleep?.minutes;
    const urgent = urgentRules(st.state?.watch, st.levels).length > 0;
    clear(warnBox);
    if (idle > 0 && urgent) {
      warnBox.append(h("p.inline-note.inline-note--notice", { role: "note" },
        h("span", { text: `Idle sleep is on: after ${idle} min with no one seen, watching sleeps and Urgent rules are not watched. ` }),
        h("a", { href: "#/settings/service", text: "Change" })));
    }
  }

  // ---- alerts
  let lastAlerts = "";
  function renderAlerts() {
    const list = unresolved(store.get().model?.alerts || []);
    const key = JSON.stringify(list.map((a) => [a.id, a.sentence, a.level]));
    if (key === lastAlerts) return;
    lastAlerts = key;
    clear(alertsBox);
    if (!list.length) { alertsBox.hidden = true; return; }
    alertsBox.hidden = false;
    alertsBox.append(h("div.cluster.cluster--between", {},
      h("h2", { id: ids.alerts, text: list.length === 1 ? "1 new alert" : `${list.length} new alerts` }),
      list.length > 1 && button({ label: "Clear all", iconName: "check", variant: "secondary", on: () => actions.ackAll() })));
    const now = ctx.nowS();
    alertsBox.append(h("div.stack", {}, list.slice(0, 3).map((a) => alertCard({ ...a, thumb: a.thumb ? api.liveUrl(a.thumb) : "" }, {
      now,
      onAck: () => actions.ack(a.id),
      onWrong: () => openSheet(a.id, "wrong"),
      onOpen: () => openSheet(a.id),
    }))));
    const shown = 3;
    if (list.length > shown) alertsBox.append(h("a.btn.btn--quiet", { href: "#/activity?filter=attention" }, h("span", { text: `See ${list.length - shown} more in Alerts` })));
  }
  async function openSheet(id, rate = null) {
    const mod = await import("./activity.js");
    mod.openAlert(ctx, id, { rate });
  }

  // ---- cameras: the slots of GET cameras (1-4, a snapshot each), else the cameras of the live state (one watched at a time)
  let lastCams = "";
  const snaps = new Map();      // camera id (a slot number with slots) -> blob URL of the newest snapshot
  const shownCams = () => {
    const st = store.get();
    if (st.slots && st.slots.length) return st.slots.filter((c) => c.connected || c.offlineSince != null);
    return cameraList(st.state, st.camNames);
  };
  function renderCams() {
    const st = store.get();
    const all = shownCams();
    const shownLive = ready() && all.length === 1 ? all[0] : null;      // one camera: the live dock above already shows it
    const cams = shownLive ? [] : all;
    const live = running();
    const key = JSON.stringify([cams.map((c) => [c.id, c.name, c.active, c.paused, c.pausedUntil, c.offlineSince,
      c.ageS == null ? null : c.ageS < 3 ? 0 : c.ageS < 60 ? Math.round(c.ageS / 5) : 99,
      snaps.has(c.id)]), live, st.state != null, shownLive && shownLive.id]);
    if (key === lastCams) return;
    lastCams = key;
    clear(camsBox);
    camsBox.hidden = false;
    if (shownLive && !cams.length) {      // the one camera is the live picture above
      camsBox.append(h("div.cluster.cluster--between", {}, h("h2.t-h3", { id: ids.cams, text: "Cameras" }),
        h("a.btn.btn--quiet", { href: "#/settings/cameras" }, h("span", { text: "Add or manage cameras" }))));
      return;
    }
    camsBox.append(h("div.cluster.cluster--between", {}, h("h2", { id: ids.cams, text: shownLive ? "Other cameras" : cams.length > 1 ? `Cameras (${cams.length})` : "Cameras" }),
      cams.length > 0 && h("a.btn.btn--quiet", { href: "#/settings/cameras" }, h("span", { text: "Manage" }))));
    if (!cams.length) {
      if (st.state == null && !live) {      // the banner above has Start watching: no second main action here
        camsBox.append(emptyState({ iconName: "camera", title: "Not watching", text: "Cameras show here while watching is on." }));
      } else {
        camsBox.append(h("div.empty", {}, h("h3", { text: "No camera yet" }), addCameraOptions(ctx, { running: live })));
      }
      return;
    }
    camsBox.append(h(`div.grid.tile-grid${cams.length > 1 ? ".tile-grid--multi" : ""}`, {}, cams.map((c) => cameraTile({
      id: c.id, name: c.name, ageS: live ? (c.active ? c.ageS : c.ageS) : null,
      offlineSince: live ? c.offlineSince ?? null : null,      // GET cameras: its page left or its frames stopped
      watch: !live ? "off" : c.paused ? "paused" : c.active ? "watching" : "paused",
      watchDetail: !live ? "" : c.pausedUntil ? `until ${clock(c.pausedUntil)}` : c.active ? "" : "(standby)",
      onRetry: () => { actions.loadSlots(); actions.refresh(); },
      src: c.active ? snaps.get(c.id) || null : null,
      onOpen: () => { if (c.active || c.connected) actions.showCamera(c.id); else ctx.go(`#/live/${encodeURIComponent(c.id)}`); },
    }))));
  }
  // a snapshot of the active camera every 2 s while its tile is on screen and the page is visible
  let snapTimer = 0, snapBusy = false, visible = true, gone = false;
  const io = typeof IntersectionObserver === "function" ? new IntersectionObserver((es) => { visible = es.some((e) => e.isIntersecting); }) : null;
  if (io) io.observe(camsBox);
  async function snap() {
    if (snapBusy || document.hidden || !visible || !ready()) return;
    const slots = store.get().slots;
    const multi = !!(slots && slots.length);
    const want = (multi ? slots.filter((c) => c.connected) : cameraList(store.get().state, store.get().camNames).filter((c) => c.active));
    if (!want.length) return;
    snapBusy = true;
    try {
      for (const cam of want) {      // one at a time: at most 4 small pictures every 2 s
        const r = await api.live(`frame.jpg?${camQs(multi ? cam.slot : 0)}`, { raw: true });
        if (gone) return;      // unmounted while the picture loaded: no blob URL is made for a view that is gone
        if (r.status !== 200) continue;
        const blob = await r.blob();
        if (gone) return;
        const url = URL.createObjectURL(blob);
        const old = snaps.get(cam.id);
        snaps.set(cam.id, url);
        const img = camsBox.querySelector(`.tile[data-cam="${CSS.escape(cam.id)}"] .tile__img`);
        if (img && old) img.src = url; else renderCams();
        if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
      }
    } catch (e) { /* the badge shows the age */ } finally { snapBusy = false; }
  }
  const slotTimer = setInterval(() => { if (!document.hidden && ready()) actions.loadSlots(); }, 10000);
  snapTimer = setInterval(snap, SNAP_MS);
  snap();

  const unsubs = [
    store.subscribe(() => { renderSetup(); renderCams(); renderWarn(); }, ["state", "notify", "status", "camNames", "levels", "slots"]),
    store.subscribe(renderAlerts, ["model"]),
  ];
  if (!store.get().notify && ready()) actions.loadNotify();
  renderSetup(); renderWarn(); renderCams(); renderAlerts();
  const tick = setInterval(() => { lastAlerts = ""; renderAlerts(); }, 60000);      // "4 min ago" stays true
  return () => {
    gone = true;
    unsubs.forEach((u) => u());
    clearInterval(snapTimer); clearInterval(tick); clearInterval(slotTimer);
    if (io) io.disconnect();
    for (const u of snaps.values()) URL.revokeObjectURL(u);
  };
}
