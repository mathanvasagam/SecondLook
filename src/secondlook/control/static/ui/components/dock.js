// The live dock: the live picture stays on screen on every page of the app (beside the page on a computer, above it on a phone).
// It holds the camera choice, the picture (tap or drag to follow, every followed person's outline), "Use this device's camera"
// (this phone or computer streams to SecondLook from inside the app: capture.js, the same sender the camera page used) and the
// "Tell me when ..." bar. While not watching it says so, with Start.
import { h, icon, clear } from "../lib/dom.js";
import { cameraList, deviceName } from "../lib/model.js";
import { wsUrl } from "../api.js";
import { button } from "./controls.js";
import { livePanel } from "./livepanel.js";
import { askSection } from "./asksection.js";
import { prefs } from "../store.js";

export function liveDock(slot, ctx) {
  const { store } = ctx;
  const head = h("div.cluster.cluster--between.dock__head");
  const body = h("div.dock__body");
  const camBar = h("div.dock__cam");
  const ask = askSection(ctx);
  slot.replaceChildren(head, body, camBar, ask.el);
  let panel = null, panelKey = "", small = prefs.get("dockSmall", false);

  const ready = () => store.get().status?.live?.state === "ready";
  const starting = () => ["starting", "warming"].includes(store.get().status?.live?.state);
  function cams() {
    const st = store.get();
    if (st.slots && st.slots.length) return st.slots.filter((c) => c.connected).map((c) => ({ ...c, isSlot: true }));
    return cameraList(st.state, st.camNames).filter((c) => c.active);
  }
  function current(list) {
    const want = prefs.get("homeCam", null);
    return list.find((c) => c.id === want) || list[0] || null;
  }
  function setSmall(v) { small = v; prefs.set("dockSmall", v); slot.classList.toggle("is-small", v); render(true); }

  function render(force = false) {
    const list = ready() ? cams() : [];
    if (own.findMine) {      // this device's camera just went live: show it once it is listed (the user may pick another after)
      const mine = list.find((x) => x.name === own.name);
      if (mine) { own.findMine = false; prefs.set("homeCam", mine.id); force = true; }
    }
    const c = current(list);
    // one camera choice in the app: what the dock shows is the camera the watch list, the "Tell me when" bar and following act on
    const slotNow = c && c.isSlot ? c.slot : 0;
    if (ready() && c && (store.get().cam || 0) !== slotNow) store.set({ cam: slotNow, camState: null });
    const key = JSON.stringify([ready(), starting(), c && c.id, list.map((x) => [x.id, x.name]), small, own.state]);
    if (key === panelKey && !force) return;
    panelKey = key;
    slot.classList.toggle("is-small", small);
    clear(head);
    head.append(h("h2.dock__title", {}, h("span.dot", { class: ready() && c ? "dot--ok" : "" }),
      h("span", { text: ready() ? (c ? c.name : "No camera yet") : starting() ? "Getting ready…" : "Not watching" })),
    h("div.cluster", {},
      list.length > 1 && h("select.input.select.dock__pick", { aria: { label: "Camera" }, on: { change: (e) => { prefs.set("homeCam", e.target.value); render(true); } } },
        list.map((x) => h("option", { value: x.id, text: x.name, selected: c && x.id === c.id }))),
      ready() && c && button({ label: small ? "Show picture" : "Hide picture", iconName: small ? "camera" : "eye-off", variant: "quiet", on: () => setSmall(!small) })));
    const panelFor = ready() && c && !small ? c.id : null;
    if (!panel || panel.cam !== panelFor) {
      if (panel) { panel.stop(); panel = null; }
      clear(body);
      if (panelFor) {
        const camN = c.isSlot ? c.slot : 0;
        panel = { ...livePanel(ctx, { camN, ownTracks: !!c.isSlot && c.slot > 0, label: `Live picture of ${c.name}` }), cam: panelFor, slot: camN };
        if (camN > 0) ctx.actions.reloadRules(camN);
        body.append(panel.el);
      } else if (!ready()) {
        body.append(h("div.dock__empty.stack.stack--tight", {},
          h("p", { text: starting() ? "SecondLook is getting ready. The live picture shows here in a minute or two." : "Start watching to see your cameras live here." }),
          !starting() && button({ label: "Start watching", iconName: "play", variant: "primary", on: () => ctx.startDialog() })));
      } else if (!c) {
        body.append(h("div.dock__empty.stack.stack--tight", {}, h("p", { text: "No camera is sending a picture yet." })));
      }
    }
    renderCamBar();
  }

  // ---- this device as a camera
  const own = { cam: null, state: "off", text: "", busy: false, findMine: false, name: "" };
  const video = h("video.dock__self", { muted: true, playsinline: true, autoplay: true, aria: { hidden: "true" } });
  video.muted = true;
  const canvas = h("canvas", { hidden: true });
  async function useThisCamera() {
    if (own.busy || (own.cam && own.cam.on)) return;      // one camera of this device, also while the permission prompt is open
    own.busy = true; own.state = "starting"; own.text = ""; render(true);
    try {
      if (!window.LVCapture) await import("../capture.js");
      own.name = `${deviceName(navigator.userAgent) || "This device"}`;
      own.cam = window.LVCapture.createCamera({ video, canvas, device: own.name, wsUrl: wsUrl("cam"), onState: (s, text) => {
        const changed = s !== own.state || text !== own.text;
        if (s === "live" && own.state !== "live") own.findMine = true;      // once: show this device's picture in the dock
        own.state = s; own.text = text;
        if (changed) render(true);      // pongs repeat "live": no re-render (an open camera list stays open)
      } });
      await own.cam.start();
    } catch (e) { own.state = "stopped"; own.text = "This device's camera could not start."; }
    own.busy = false;
    render(true);
  }
  function stopThisCamera() { if (own.cam) own.cam.stop(); own.cam = null; own.busy = false; own.state = "off"; own.findMine = false; render(true); }
  const OWN_TEXT = { starting: "Turning on this device's camera…", live: "This device's camera is on.", standby: "This device's camera is ready; another camera is shown.",
    offline: "This device's camera lost the connection. Trying again…", blocked: "", stopped: "" };
  function renderCamBar() {
    clear(camBar);
    const on = !!(own.cam && own.cam.on) || own.busy;
    if (!ready() && !on) return;
    camBar.append(h("div.cluster.cluster--between", {},
      (() => {
        const said = on ? OWN_TEXT[own.state] || own.text : own.state === "blocked" || own.state === "stopped" ? own.text : "";
        return said ? h("p.t-small", { text: said, role: "status" }) : h("p.t-small.t-muted.dock__hint", { text: "Use this phone or computer as a camera too." });
      })(),
      own.busy ? h("p.t-small.t-muted", { text: "Waiting for the camera…" }) : on ? h("div.cluster", {},
        own.state === "standby" && button({ label: "Show this one", iconName: "camera", variant: "quiet", on: () => own.cam.use() }),
        button({ label: "Turn off this camera", iconName: "stop", variant: "secondary", on: stopThisCamera }))
        : button({ label: "Use this device's camera", iconName: "camera", variant: "secondary", on: useThisCamera })));
    if (on) camBar.append(video);
  }

  const unsubs = [store.subscribe(() => render(), ["status", "slots", "state", "camNames"]), store.subscribe(ask.render, ["status", "state"]),
    store.subscribe((st) => {      // the camera picked in the watch list is shown here too
      const want = (st.slots || []).find((x) => x.slot === (st.cam || 0) && x.connected);
      if (want && prefs.get("homeCam", null) !== want.id && (current(cams()) || {}).slot !== want.slot) { prefs.set("homeCam", want.id); render(true); }
    }, ["cam"])];
  // another camera's followed people come from its own state (state?cam=<slot>): kept fresh while it is shown
  const camPoll = setInterval(() => {
    const n = panel && panel.slot;
    if (n > 0 && ready() && !document.hidden) ctx.actions.reloadRules(n);
  }, 10000);
  render(true);
  return {
    useThisCamera, render: () => render(true),
    stop() { clearInterval(camPoll); unsubs.forEach((u) => u()); if (panel) panel.stop(); stopThisCamera(); },
  };
}
