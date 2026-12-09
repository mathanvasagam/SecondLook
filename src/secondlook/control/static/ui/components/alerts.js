// Alert card (Home, pinned until resolved) and the full-screen Urgent screen (section 10).
import { h, icon, openModal } from "../lib/dom.js";
import { clock, relTime, certainty } from "../lib/format.js";
import { button } from "./controls.js";
import { levelChip } from "./status.js";

function thumb(alert, cls = "thumb") {
  return h(`div.${cls}.is-media`, {},
    alert.thumb ? h("img", { src: alert.thumb, alt: "" }) : h("div.thumb__placeholder", {}, icon("play")),
    alert.clipS && h("span.thumb__len.t-num", { text: `${alert.clipS} s` }));
}

/** alert: {level, what, confirm, camera, t, thumb, clipS, why, ack: {by, t}, escalation, wrong}.
 * actions: {onAck, onWrong, onOpen}. States: open, acknowledged by someone, marked wrong, loading. */
export function alertCard(alert, { now = alert.t, onAck = null, onWrong = null, onOpen = null, loading = false } = {}) {
  if (loading) {
    return h("article.card.alert-card.is-loading", { aria: { busy: "true", label: "Loading alert" } },
      h("div.thumb.skeleton"), h("div.stack.stack--tight.grow", {}, h("span.skeleton.skeleton--chip"), h("span.skeleton.skeleton--line"),
        h("span.skeleton.skeleton--line.skeleton--short")));
  }
  const c = certainty(alert.confirm, alert.what);
  const resolved = alert.ack || alert.wrong;
  const title = h("h3.alert-card__title", {},
    h("button.alert-card__open", { type: "button", on: onOpen ? { click: onOpen } : null }, h("span", { text: c.text })));
  const body = h("div.alert-card__body", {},
    h("div.cluster", {}, levelChip(alert.level)),
    title,
    h("p.t-small.t-muted", { text: `${alert.camera} · ${clock(alert.t)} (${relTime(alert.t, now)})` }),
    alert.why && h("p.alert-card__why", { text: alert.why }),
    alert.escalation && !resolved && h("p.alert-card__escalation.t-small", {}, icon("refresh"), h("span", { text: alert.escalation })),
    alert.ack && h("p.alert-card__resolved", { role: "status" }, icon("check"), h("span", { text: `${alert.ack.by} is handling it${alert.ack.t ? `, ${clock(alert.ack.t)}` : ""}` })),
    alert.wrong && h("p.alert-card__resolved", { role: "status" }, icon("x"), h("span", { text: "Marked as a false alarm. Thanks, this teaches it." })),
    !resolved && h("div.cluster.alert-card__actions", {},
      button({ label: "Dismiss", iconName: "check", variant: "secondary", on: onAck }),
      button({ label: "It's wrong", iconName: "x", variant: "secondary", on: onWrong })));
  return h(`article.card.alert-card.alert-card--${alert.level}`, { class: resolved ? "is-resolved" : "", dataset: { level: alert.level } },
    thumb(alert), body);
}

/** Full-screen Urgent screen: clip, what and where, then three actions: handling, call the contact, false alarm. Returns the <dialog>;
 * `present()` shows it modally (focus trapped, returns focus). `inline: true` renders it as a block for the gallery. */
export function urgentScreen(alert, { contact = null, onHandle = null, onFalse = null, inline = false } = {}) {
  const c = certainty(alert.confirm, alert.what);
  const close = (fn) => () => { if (fn) fn(); if (!inline && dlg.open) dlg.close(); };
  const content = h("div.urgent__inner", {},
    h("p.urgent__level", {}, icon("alert-triangle"), h("span", { text: "Urgent" })),
    h("h2.urgent__title", { id: `urgent-${alert.id || "x"}`, text: c.text }),
    h("p.urgent__where", { text: `${alert.camera} · ${clock(alert.t)}` }),
    thumb(alert, "urgent__clip"),
    alert.escalation && h("p.urgent__escalation", {}, icon("refresh"), h("span", { text: alert.escalation })),
    h("div.urgent__actions", {},
      button({ label: "I'm handling it", iconName: "check", variant: "primary", block: true, on: close(onHandle), attrs: { autofocus: !inline } }),
      contact && h("a.btn.btn--secondary.btn--block", { href: `tel:${contact.phone}` }, icon("phone"), h("span", { text: `Call ${contact.name}` })),
      button({ label: "False alarm", iconName: "x", variant: "quiet", block: true, on: close(onFalse) })));
  const dlg = h(inline ? "div.urgent.urgent--inline" : "dialog.urgent", {
    role: inline ? "region" : "alertdialog", aria: { labelledby: `urgent-${alert.id || "x"}`, modal: inline ? null : "true" },
  }, content);
  dlg.present = () => openModal(dlg);
  return dlg;
}

/** 5 Dec 2026: the Urgent pop-up. A small card in a corner (never covering the page): what and where, a still, where the alert was
 * sent, then Call and Text for the saved contact and Dismiss. Returns the element with `close()`; `open` is true until closed. */
export function alertPopup(alert, { contact = null, sent = "", onDismiss = null, settingsHref = "#/settings/notifications" } = {}) {
  const c = certainty(alert.confirm, alert.what);
  const phone = contact && contact.phone ? String(contact.phone).replace(/[^\d+]/g, "") : "";
  const who = (contact && contact.name) || "contact";
  const el = h("aside.alert-popup", { role: "alertdialog", aria: { label: `Urgent: ${c.text}` } },
    h("div.alert-popup__head", {},
      h("p.alert-popup__level", {}, icon("alert-triangle"), h("span", { text: "Urgent" })),
      h("button.toast__close", { type: "button", aria: { label: "Dismiss" }, on: { click: () => { el.close(); if (onDismiss) onDismiss(); } } }, icon("x"))),
    h("p.alert-popup__title", { text: c.text }),
    h("p.t-small.t-muted", { text: `${alert.camera} · ${clock(alert.t)}` }),
    alert.thumb && h("div.alert-popup__thumb", {}, h("img", { src: alert.thumb, alt: "" })),
    sent && h("p.t-small.t-muted.alert-popup__sent", {}, icon("send"), h("span", { text: sent })),
    h("div.alert-popup__actions", {},
      phone && h("a.btn.btn--primary", { href: `tel:${phone}` }, icon("phone"), h("span", { text: `Call ${who}` })),
      phone && h("a.btn.btn--secondary", { href: `sms:${phone}` }, icon("send"), h("span", { text: `Text ${who}` })),
      !phone && h("a.btn.btn--quiet", { href: settingsHref, on: { click: () => el.close() } }, icon("phone"), h("span", { text: "Add a number to call" })),
      button({ label: "Dismiss", iconName: "check", variant: "secondary", on: () => { el.close(); if (onDismiss) onDismiss(); } })));
  el.open = true;
  el.close = () => { if (!el.open) return; el.open = false; el.remove(); };
  return el;
}
