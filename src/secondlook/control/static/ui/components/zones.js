// Zones and privacy masks (section 3, Settings > Cameras): drawn on the camera picture by tapping corners, or without dragging or
// precise pointing (WCAG 2.5.7): a preset region, grid cells, and nudge buttons. Masks are hatched. zoneOverlay() draws saved zones
// and people outlines on any picture.
import { h, icon, nextId } from "../lib/dom.js";
import { ZONE_PRESETS, gridRect, nudge, zoneProblem, zoneNorm, zoneKey } from "../lib/model.js";
import { button, iconButton, field, segmented } from "./controls.js";

const NS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs = {}, ...children) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) el.setAttribute(k, String(v));
  for (const c of children.flat()) if (c) el.append(c);
  return el;
}
const pts = (points) => points.map((p) => `${p[0]},${p[1]}`).join(" ");

/** An SVG layer (0..1 coordinates) with zones, masks, a draft, people boxes ({box: [x1,y1,x2,y2] in 0..1, label, picked}) and the
 * outlines of followed people (SAM 3 masks: [[x, y], ...] in 0..1). */
export function zoneOverlay({ zones = [], draft = null, people = [], outlines = [] } = {}) {
  const pid = nextId("hatch");
  return svg("svg", { class: "zone-layer", viewBox: "0 0 1 1", preserveAspectRatio: "none", "aria-hidden": "true" },
    svg("defs", {}, svg("pattern", { id: pid, width: 0.02, height: 0.02, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" },
      svg("rect", { width: 0.01, height: 0.02, class: "zone-hatch" }))),
    zones.map((z) => svg("polygon", { points: pts(z.points), class: z.kind === "ignore" ? "zone-shape zone-shape--mask" : "zone-shape",
      fill: z.kind === "ignore" ? `url(#${pid})` : null, "vector-effect": "non-scaling-stroke" })),
    draft && draft.length > 0 && svg(draft.length > 2 ? "polygon" : "polyline", { points: pts(draft), class: "zone-shape zone-shape--draft", "vector-effect": "non-scaling-stroke" }),
    people.map((p) => svg("rect", { x: p.box[0], y: p.box[1], width: Math.max(0, p.box[2] - p.box[0]), height: Math.max(0, p.box[3] - p.box[1]),
      class: p.picked ? "person-box person-box--picked" : "person-box", "vector-effect": "non-scaling-stroke" })),
    outlines.filter((o) => o.length > 2).map((o) => svg("polygon", { points: pts(o), class: "person-mask", "vector-effect": "non-scaling-stroke" })));
}

/** The editor. picture: an element (img or canvas) shown under the shapes; zones: the saved list; onSave(zones) -> Promise. */
export function zoneEditor({ picture, zones = [], onSave }) {
  let list = zones.map((z) => ({ ...z, points: z.points.map((p) => [...p]) }));
  let draft = [], cells = new Set(), kind = "zone", dirty = false;
  const msg = h("p.t-small", { role: "status" });
  const stage = h("div.zone-stage.is-media", { aria: { label: "Camera picture. Tap to add a corner." } }, picture);
  const draw = () => {
    const old = stage.querySelector(".zone-layer");
    const layer = zoneOverlay({ zones: list, draft });
    if (old) old.replaceWith(layer); else stage.append(layer);
    for (const b of grid.children) b.setAttribute("aria-pressed", String(cells.has(Number(b.dataset.cell))));
    renderList();
  };
  stage.addEventListener("click", (e) => {
    const r = stage.getBoundingClientRect();
    draft = [...draft, zoneNorm(e.clientX - r.left, e.clientY - r.top, r.width, r.height)];
    cells.clear();
    msg.textContent = `${draft.length} ${draft.length === 1 ? "corner" : "corners"}. Add a name and press Add.`;
    draw();
  });
  const grid = h("div.zone-grid", { role: "group", aria: { label: "Grid cells: pick the cells the region covers" } },
    Array.from({ length: 16 }, (_, i) => h("button.zone-grid__cell", { type: "button", dataset: { cell: String(i) }, aria: { pressed: "false",
      label: `Row ${Math.floor(i / 4) + 1}, column ${(i % 4) + 1}` }, on: { click: () => {
      if (cells.has(i)) cells.delete(i); else cells.add(i);
      draft = gridRect([...cells]) || [];
      draw();
    } } })));
  const presetId = nextId("preset");
  const preset = h("select.input.select", { id: presetId, on: { change: () => {
    const p = ZONE_PRESETS.find((x) => x[0] === preset.value);
    draft = p ? p[2].map((q) => [...q]) : [];
    cells.clear();
    draw();
  } } }, h("option", { value: "", text: "Choose a region" }), ZONE_PRESETS.map(([id, label]) => h("option", { value: id, text: label })));
  const move = (dx, dy) => () => { if (draft.length) { draft = nudge(draft, dx, dy); draw(); } };
  const nudges = h("div.cluster", { role: "group", aria: { label: "Move the new region" } },
    iconButton({ iconName: "chevron", label: "Move left", on: move(-0.05, 0), attrs: { class: "rot-180" } }),
    iconButton({ iconName: "chevron", label: "Move up", on: move(0, -0.05), attrs: { class: "rot-270" } }),
    iconButton({ iconName: "chevron", label: "Move down", on: move(0, 0.05), attrs: { class: "rot-90" } }),
    iconButton({ iconName: "chevron", label: "Move right", on: move(0.05, 0) }),
    button({ label: "Undo corner", iconName: "undo", variant: "quiet", on: () => { draft = draft.slice(0, -1); draw(); } }),
    button({ label: "Clear", iconName: "x", variant: "quiet", on: () => { draft = []; cells.clear(); preset.value = ""; draw(); } }));
  const nameField = field({ label: "Name", placeholder: "front door", hint: "Rules can name it: \"tell me when someone is at the front door\"." });
  const nameInput = nameField.querySelector("input");
  const add = () => {
    const why = zoneProblem(nameInput.value, draft, list);
    if (why) { msg.textContent = why; return; }
    list = [...list, { name: zoneKey(nameInput.value), kind, points: draft }];
    draft = []; cells.clear(); preset.value = ""; nameInput.value = ""; dirty = true;
    msg.textContent = "Added. Save to keep it.";
    draw();
  };
  const listEl = h("ul.zone-list.plain-list.stack.stack--tight");
  function renderList() {
    listEl.replaceChildren(...(list.length ? list.map((z) => h("li.zone-item", {},
      icon(z.kind === "ignore" ? "eye-off" : "zone"),
      h("span.grow", {}, h("span.t-strong", { text: z.name }), h("span.t-small.t-muted", { text: z.kind === "ignore" ? " · privacy mask: never looked at" : " · zone" })),
      button({ label: "Delete", iconName: "trash", variant: "quiet", className: "btn--danger-quiet",
        attrs: { "aria-label": `Delete ${z.name}` }, on: () => { list = list.filter((x) => x !== z); dirty = true; msg.textContent = "Deleted. Save to keep the change."; draw(); } })))
      : [h("li.t-muted", { text: "No zones or masks yet." })]));
  }
  const save = button({ label: "Save zones", iconName: "check", variant: "primary", on: async () => {
    if (!dirty) { msg.textContent = "Nothing to save."; return; }
    try { list = (await onSave(list)) || list; dirty = false; msg.textContent = "Saved."; draw(); }
    catch (e) { msg.textContent = `Not saved: ${e.message || "try again"}.`; }
  } });
  const el = h("div.zone-editor.stack", {},
    h("div.zone-editor__pic", {}, stage),
    h("div.stack.stack--tight", {},
      h("div.field.field--inline", {}, h("label.field__label", { for: presetId, text: "Region" }), preset),
      h("p.t-small.t-muted", { text: "Or pick grid cells, or tap the corners on the picture." }),
      grid, nudges),
    h("div.stack.stack--tight", {}, nameField,
      segmented({ label: "Kind", value: kind, onChange: (v) => { kind = v; },
        options: [{ value: "zone", label: "Zone", iconName: "zone" }, { value: "ignore", label: "Privacy mask", iconName: "eye-off" }]}),
      h("div.cluster", {}, button({ label: "Add", iconName: "plus", variant: "secondary", on: add }), save)),
    msg, listEl);
  el.setZones = (z) => { if (!dirty) { list = z.map((x) => ({ ...x, points: x.points.map((p) => [...p]) })); draw(); } };
  draw();
  return el;
}
