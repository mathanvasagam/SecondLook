// Feedback: toast with Undo (10 s), confirm dialog (focus trapped, returns focus), empty state, skeleton.
import { h, icon, openModal, nextId } from "../lib/dom.js";
import { button } from "./controls.js";

/** The toast region (one per page, polite live region: the toasts in it are announced, they carry no role of their own). */
export function toastHost() {
  return h("div.toast-host", { role: "region", aria: { label: "Notifications", live: "polite" } });
}

/** A toast with an optional Undo; disappears after `ms` (10 s with Undo). Returns the element; `persist` keeps it (gallery). */
export function toast(host, { text, undo = null, action = null, ms = null, persist = false, tone = "neutral" } = {}) {
  const life = ms ?? (undo || action ? 10000 : 5000);
  let timer = null;
  const done = () => { clearTimeout(timer); el.remove(); };
  const el = h(`div.toast.toast--${tone}`, {},
    tone === "ok" && icon("check"),
    h("p.grow", { text }),
    undo && button({ label: "Undo", iconName: "undo", variant: "on-tone", on: () => { done(); undo(); } }),
    action && button({ label: action.label, iconName: action.iconName || null, variant: "on-tone", on: () => { done(); action.on(); } }),
    h("button.toast__close", { type: "button", aria: { label: "Dismiss" }, on: { click: done } }, icon("x")),
    undo && h("span.toast__timer", { aria: { hidden: "true" } }));
  if (undo) el.style.setProperty("--life", `${life}ms`);
  if (host) host.append(el);
  if (!persist) timer = setTimeout(done, life);
  return el;
}

/** Confirm dialog. Resolves true on confirm, false on cancel or Escape. Cancel gets the first focus (safe default). */
export function confirmDialog({ title, body = "", confirmLabel = "Remove", cancelLabel = "Keep it", danger = true, inline = false } = {}) {
  const titleId = nextId("dlg"), bodyId = `${titleId}-b`;
  let resolve = () => {};
  const result = new Promise((r) => { resolve = r; });
  const cancel = button({ label: cancelLabel, variant: "secondary", on: () => { resolve(false); if (!inline) dlg.close(); }, attrs: { autofocus: !inline } });
  const ok = button({ label: confirmLabel, iconName: danger ? "trash" : "check", variant: danger ? "danger" : "primary",
    on: () => { resolve(true); if (!inline) dlg.close(); } });
  const dlg = h(inline ? "div.dialog.dialog--inline" : "dialog.dialog", { role: inline ? "region" : "alertdialog", aria: { labelledby: titleId, describedby: body ? bodyId : null } },
    h("h2.dialog__title", { id: titleId, text: title }),
    body && h("p", { id: bodyId, text: body }),
    h("div.dialog__actions", {}, cancel, ok));
  if (!inline) dlg.addEventListener("close", () => resolve(false));
  dlg.present = () => { openModal(dlg, { initial: cancel }); return result; };
  dlg.result = result;
  return dlg;
}

/** Empty state: icon, what is empty in plain words, and the one next step. */
export function emptyState({ iconName = "info", title, text = "", actionLabel = "", actionIcon = "plus", onAction = null }) {
  return h("div.empty", {},
    h("span.empty__icon", {}, icon(iconName)),
    h("h3", { text: title }),
    text && h("p.t-muted", { text }),
    actionLabel && button({ label: actionLabel, iconName: actionIcon, variant: "primary", on: onAction }));
}

/** Skeleton block: lines of placeholder while loading (no layout shift when the content arrives). */
export function skeleton({ lines = 3, media = false, label = "Loading" } = {}) {
  return h("div.skeleton-block", { aria: { busy: "true", label }, role: "status" },
    media && h("div.skeleton.skeleton--media"),
    Array.from({ length: lines }, (_, i) => h("span.skeleton.skeleton--line", { class: i === lines - 1 ? "skeleton--short" : "" })));
}
