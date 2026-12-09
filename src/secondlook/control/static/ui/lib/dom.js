// DOM helpers of the UI: elements are built with createElement and textContent only (never HTML strings; strict CSP, no inline code).

const SVG_NS = "http://www.w3.org/2000/svg";
export const SPRITE = new URL("../icons.svg", import.meta.url).pathname;

let uid = 0;
/** A unique id for label / aria wiring: "lv-3". */
export const nextId = (prefix = "lv") => `${prefix}-${++uid}`;

/** h("button.btn.btn--primary", {type: "button", on: {click}}, "Start"). Props: class, text, dataset, aria (object),
 * on (events), hidden, and any attribute; null / false props are skipped. Children: nodes, strings, arrays, null. */
export function h(tag, props = {}, ...children) {
  const [name, ...classes] = tag.split(".");
  const el = document.createElement(name || "div");
  if (classes.length) el.classList.add(...classes);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.classList.add(...String(v).split(/\s+/).filter(Boolean));
    else if (k === "text") el.textContent = v;
    else if (k === "on") for (const [ev, fn] of Object.entries(v)) el.addEventListener(ev, fn);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (k === "aria") for (const [a, av] of Object.entries(v)) { if (av != null) el.setAttribute(`aria-${a}`, String(av)); }
    else if (k === "style") throw new Error("inline styles are not allowed (CSP); use a class or setProperty");
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  append(el, children);
  return el;
}

/** Appends nodes, strings (as text) and nested arrays; skips null / false. */
export function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

/** An icon from the sprite; decorative (aria-hidden) unless a label is given. */
export function icon(name, label = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", `icon icon--${name}`);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("focusable", "false");
  if (label) { svg.setAttribute("role", "img"); svg.setAttribute("aria-label", label); }
  else svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `${SPRITE}#${name}`);
  svg.append(use);
  return svg;
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/** addEventListener that returns its own remover. */
export function on(el, type, fn, opts) {
  el.addEventListener(type, fn, opts);
  return () => el.removeEventListener(type, fn, opts);
}

/** A deep clone of <template id="..."> content (its first element when there is one). */
export function template(id) {
  const t = document.getElementById(id);
  if (!(t instanceof HTMLTemplateElement)) throw new Error(`no template #${id}`);
  const frag = t.content.cloneNode(true);
  return frag.firstElementChild && frag.childElementCount === 1 ? frag.firstElementChild : frag;
}

/** Removes all children one by one. */
export function clear(el) {
  while (el.firstChild) el.firstChild.remove();
  return el;
}

const FOCUSABLE = "a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1']), summary";

export const focusables = (root) => $$(FOCUSABLE, root).filter((el) => !el.closest("[hidden]") && el.getClientRects().length > 0);

/** Opens a <dialog> modally: Tab stays inside, Escape closes, focus returns to the opener on close. */
export function openModal(dialog, { initial = null } = {}) {
  const opener = document.activeElement;
  if (!dialog.isConnected) document.body.append(dialog);
  const trap = (e) => {
    if (e.key !== "Tab") return;
    const f = focusables(dialog);
    if (!f.length) return;
    const first = f[0], last = f[f.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  };
  dialog.addEventListener("keydown", trap);
  dialog.addEventListener("close", () => {
    dialog.removeEventListener("keydown", trap);
    if (opener && opener.isConnected && typeof opener.focus === "function") opener.focus();
  }, { once: true });
  dialog.showModal();
  const target = initial || $("[autofocus]", dialog) || focusables(dialog)[0];
  if (target) target.focus();
  return dialog;
}
