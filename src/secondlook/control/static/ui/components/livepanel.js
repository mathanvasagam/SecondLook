// The live picture of one camera, used by Home (while watching) and the Live view: the pushed video (/live/ws/video), people boxes
// with their label or name, the SAM outline of every followed person, the zones, the picture badge, Pause. Follow a person by tapping
// them, by dragging a box around them (or an object), or with the buttons under the picture; Stop following on the same buttons.
import { h, icon, clear } from "../lib/dom.js";
import { pictureBadge } from "../lib/format.js";
import { camQs } from "../lib/model.js";
import { videoSocket } from "../live.js";
import { pictureBadgeEl } from "./camera.js";
import { button } from "./controls.js";
import { zoneOverlay } from "./zones.js";

const DRAG_PX = 12;      // a press that moves less than this is a tap

/** Where the picture is drawn inside an element of size (w, h) with object-fit: contain of a (fw, fh) frame. */
export function containRect(w, h, fw, fh) {
  if (!fw || !fh || !w || !h) return { x: 0, y: 0, w, h };
  const s = Math.min(w / fw, h / fh);
  return { x: (w - fw * s) / 2, y: (h - fh * s) / 2, w: fw * s, h: fh * s };
}

/** -> {el, stop}. camN: the camera slot (0 = the one camera); ownTracks: this slot's people come from its own video socket. */
export function livePanel(ctx, { camN = 0, ownTracks = false, label = "Live picture", compact = false, onOpen = null } = {}) {
  const { store, api } = ctx;
  let camTracks = null;
  const canvas = h("canvas.live-canvas", { role: "img", aria: { label } });
  const g = canvas.getContext("2d");
  const badgeSlot = h("div.live-badge");
  const layerSlot = h("div.live-layer");
  const tagSlot = h("div.live-tags", { aria: { hidden: "true" } });
  const band = h("div.live-band", { hidden: true });
  const stage = h("div.live-stage.is-media", {}, canvas, layerSlot, tagSlot, band, badgeSlot);
  const pauseBtn = button({ label: "Pause", iconName: "pause", variant: "quiet", attrs: { "aria-pressed": "false" } });
  const peopleBox = h("div.cluster.live-people", { aria: { live: "off" } });
  const hint = h("p.t-small.t-muted", { text: "Tap a person, or drag a box around someone or something, to follow them." });
  const bar = h("div.cluster.cluster--between.live__bar", {}, hint,
    h("div.cluster", {}, onOpen && button({ label: "Full screen", iconName: "chevron", variant: "quiet", on: onOpen }), pauseBtn));
  const el = h(`div.live${compact ? ".live--compact" : ""}`, {}, stage, bar, peopleBox);

  let lastPaint = 0, frameW = 0, frameH = 0, frameT = null, zones = [], paused = false;
  const video = videoSocket({
    cam: camN,
    onFrame: (bm, hdr) => {
      requestAnimationFrame(() => {
        if (canvas.width !== bm.width || canvas.height !== bm.height) {
          canvas.width = bm.width; canvas.height = bm.height;
          stage.style.aspectRatio = `${bm.width} / ${bm.height}`;
          frameW = bm.width; frameH = bm.height;
          fitLayers();
        }
        g.drawImage(bm, 0, 0);
        frameW = bm.width; frameH = bm.height; frameT = hdr.t; lastPaint = performance.now();      // before close(): it zeroes the size
        bm.close();
      });
    },
    onTracks: (t) => { if (ownTracks) { camTracks = t; drawLayer(); renderPeople(); } else store.set({ tracks: t }); },
    onClose: (meaning) => { if (meaning === "toomany") ctx.toast("Too many open screens. Close one and the picture comes back."); },
  });
  pauseBtn.addEventListener("click", () => {
    paused = !paused;
    video.setPaused(paused);
    pauseBtn.setAttribute("aria-pressed", String(paused));
    pauseBtn.querySelector("span").textContent = paused ? "Resume" : "Pause";
    const use = pauseBtn.querySelector("use");
    if (use) use.setAttribute("href", use.getAttribute("href").replace(/#.*/, paused ? "#play" : "#pause"));
  });

  let lastBadge = "";
  const badgeTimer = setInterval(() => {
    const ageS = lastPaint ? (performance.now() - lastPaint) / 1000 : null;
    const off = ((store.get().slots || []).find((c) => c.slot === camN) || {}).offlineSince ?? null;
    const b = paused ? { kind: "stale", text: "Paused", dim: false } : pictureBadge({ ageS, offlineSince: off != null && (ageS == null || ageS >= 3) ? off : null });
    const key = `${b.kind}|${b.text}`;
    if (key === lastBadge) return;
    lastBadge = key;
    badgeSlot.replaceChildren(pictureBadgeEl(b));
    stage.classList.toggle("is-dim", !!b.dim && !paused);
  }, 1000);

  /** The boxes, outlines and name tags cover exactly the drawn picture (not the bars beside it when the stage is wider). */
  function fitLayers() {
    const c = containRect(canvas.clientWidth, canvas.clientHeight, frameW, frameH);
    for (const l of [layerSlot, tagSlot]) Object.assign(l.style, { left: `${c.x}px`, top: `${c.y}px`, width: `${c.w}px`, height: `${c.h}px`, right: "auto", bottom: "auto" });
  }
  const ro = typeof ResizeObserver === "function" ? new ResizeObserver(fitLayers) : null;
  if (ro) ro.observe(canvas);
  const tracks = () => (ownTracks ? camTracks : store.get().tracks || store.get().state?.tracks);
  // camera 0's follow state is the live state's; another camera's is its own (state?cam=<slot>, kept as camState), never camera 0's
  const camState = () => { const cs = store.get().camState; return camN === 0 ? store.get().state : cs && cs.cam === camN ? cs : null; };
  const picked = () => new Map(camN === 0 ? (store.get().state?.focus?.people || []).map((p) => [p.track_id, p]) : []);
  const followedLabels = () => new Set([...(camN === 0 ? store.get().state?.focus?.people || [] : []).map((p) => p.label),
    ...(Array.isArray(camState()?.following) ? camState().following : []).map((f) => f.label || f.key).filter((k) => k && !String(k).startsWith("look:"))]);
  function persons() {
    const t = tracks();
    if (!t || !t.persons || !t.w) return [];
    return t.persons.map((p) => ({ ...p, nbox: [p.box[0] / t.w, p.box[1] / t.h, p.box[2] / t.w, p.box[3] / t.h], t: t.t, w: t.w, h: t.h }));
  }
  /** The SAM outline of every followed person in view, in 0..1 (the tracks message's `masks`, frame pixels). */
  function outlines() {
    const t = tracks();
    if (!t || !Array.isArray(t.masks) || !t.w || !t.h) return [];
    return t.masks.filter((m) => Array.isArray(m.poly)).map((m) => m.poly.map(([x, y]) => [x / t.w, y / t.h]));
  }
  const nameOf = (lab) => { const n = (store.get().state?.faces?.names || {})[lab]; return n ? `${n} (${lab})` : lab; };
  function drawLayer() {
    const pk = picked(), fl = followedLabels();
    const ps = persons();
    layerSlot.replaceChildren(zoneOverlay({ zones, people: ps.map((p) => ({ box: p.nbox, picked: pk.has(p.id) || !!p.selected || fl.has(p.label) })), outlines: outlines() }));
    clear(tagSlot);
    for (const p of ps) {
      const lab = (pk.get(p.id) || {}).label || p.label;
      if (!lab) continue;
      const on = pk.has(p.id) || !!p.selected || fl.has(lab);
      const tag = h(`span.live-tag${on ? ".is-on" : ""}`, { text: nameOf(lab) });
      tag.style.left = `${(p.nbox[0] * 100).toFixed(2)}%`;
      tag.style.top = `${(p.nbox[1] * 100).toFixed(2)}%`;
      tagSlot.append(tag);
    }
  }
  let lastPeople = "";
  function renderPeople() {
    const pk = picked(), fl = followedLabels();
    const ps = persons();
    const names = store.get().state?.faces?.names || {};
    const key = JSON.stringify([ps.map((p) => [p.id, p.label]), [...pk.keys()], [...fl], names]);
    if (key === lastPeople) return;
    lastPeople = key;
    clear(peopleBox);
    if (!ps.length) { peopleBox.append(h("p.t-small.t-muted", { text: "No one in view." })); return; }
    for (const p of ps) {
      const f = pk.get(p.id);
      const lab = f ? f.label : p.label;
      const on = !!f || (lab && fl.has(lab));
      const name = lab ? nameOf(lab) : `Person ${p.id}`;
      peopleBox.append(on
        ? button({ label: `Stop following ${name}`, iconName: "x", variant: "secondary", on: () => unfollow(lab) })
        : button({ label: `Follow ${name}`, iconName: "person", variant: "quiet", on: () => select({ x: (p.box[0] + p.box[2]) / 2, y: (p.box[1] + p.box[3]) / 2, t: p.t, disp_w: p.w, disp_h: p.h }) }));
    }
  }
  async function select(body) {
    try {
      const j = await api.live(`focus/select?${camQs(camN)}`, { body });
      ctx.toast(`Following ${j.person ? nameOf(j.person) : "them"}. Say what to watch for, or it just follows.`, { tone: "ok" });
    } catch (err) {
      ctx.toast(err.status === 404 || err.status === 400 ? "No one there. Tap on a person, or drag a box around them." : api.explain(err, "Following"));
    }
  }
  async function unfollow(lab) {
    try { await api.live(`focus/remove?${camQs(camN)}`, { body: { label: lab } }); ctx.toast(`Stopped following ${nameOf(lab)}.`); }
    catch (e) { ctx.toast(api.explain(e, "Stopping")); }
  }

  // ---- tap to follow, or drag a box (in picture pixels of the drawn frame: the backend scales disp_w/disp_h to its frame)
  let down = null;
  const local = (e) => {
    const r = canvas.getBoundingClientRect();
    const c = containRect(r.width, r.height, frameW, frameH);
    return { x: Math.min(Math.max(e.clientX - r.left - c.x, 0), c.w), y: Math.min(Math.max(e.clientY - r.top - c.y, 0), c.h), c };
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !frameW) return;
    down = { ...local(e), id: e.pointerId, moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!down || e.pointerId !== down.id) return;
    const p = local(e);
    if (!down.moved && Math.hypot(p.x - down.x, p.y - down.y) < DRAG_PX) return;
    down.moved = true;
    e.preventDefault();
    const x0 = Math.min(p.x, down.x), y0 = Math.min(p.y, down.y);
    band.hidden = false;
    Object.assign(band.style, { left: `${down.c.x + x0}px`, top: `${down.c.y + y0}px`, width: `${Math.abs(p.x - down.x)}px`, height: `${Math.abs(p.y - down.y)}px` });
  });
  const finish = (e) => {
    if (!down || e.pointerId !== down.id) return;
    const d = down; down = null;
    band.hidden = true;
    if (e.type === "pointercancel") return;
    const p = local(e);
    const size = { t: frameT, disp_w: d.c.w, disp_h: d.c.h };
    if (d.moved) {
      const box = [Math.min(p.x, d.x), Math.min(p.y, d.y), Math.max(p.x, d.x), Math.max(p.y, d.y)];
      if (box[2] - box[0] < DRAG_PX || box[3] - box[1] < DRAG_PX) return;
      select({ box, ...size });
    } else select({ x: d.x, y: d.y, ...size });
  };
  canvas.addEventListener("pointerup", finish);
  canvas.addEventListener("pointercancel", finish);

  (async () => { try { zones = (await api.live(`zones?${camQs(camN)}`)).zones || []; drawLayer(); } catch (e) { /* no zones */ } })();
  const unsubs = [
    store.subscribe(() => { drawLayer(); renderPeople(); }, ["tracks", "state", "camState"]),
    store.subscribe((st) => { if (st.model && st.model.zones) { zones = st.model.zones; drawLayer(); } }, ["model"]),
  ];
  renderPeople();
  return { el, stop: () => { if (ro) ro.disconnect(); video.stop(); clearInterval(badgeTimer); unsubs.forEach((u) => u()); } };
}
