// Basic controls: buttons, icon buttons, static chips, text fields, Details disclosure.
import { h, icon, nextId } from "../lib/dom.js";

/** variant: "primary" (one per surface) | "secondary" | "quiet" | "danger" | "on-tone". */
export function button({ label, iconName = null, variant = "secondary", on = null, type = "button", disabled = false, busy = false,
  block = false, className = "", attrs = {} } = {}) {
  return h(`button.btn.btn--${variant}`, {
    type, disabled: disabled || busy, class: [block && "btn--block", busy && "is-busy", className].filter(Boolean).join(" "),
    aria: { busy: busy ? "true" : null }, on: on ? { click: on } : null, ...attrs,
  }, iconName && icon(iconName), h("span", { text: busy ? `${label}…` : label }));
}

/** A 44 px square button with an icon and an accessible name. */
export function iconButton({ iconName, label, on = null, variant = "quiet", pressed = null, disabled = false, attrs = {} }) {
  return h(`button.btn.btn--icon.btn--${variant}`, {
    type: "button", disabled, aria: { label, pressed: pressed == null ? null : String(pressed) }, title: label,
    on: on ? { click: on } : null, ...attrs,
  }, icon(iconName));
}

/** A small label with an optional icon; tone: "neutral" | "urgent" | "notice" | "ok" | "info" | "offline" | "primary". */
export function chip({ text, iconName = null, tone = "neutral", className = "" }) {
  return h(`span.chip.chip--${tone}`, { class: className }, iconName && icon(iconName), h("span", { text }));
}

/** A labelled text input or textarea with hint and error text wired by aria-describedby. */
export function field({ label, value = "", placeholder = "", multiline = false, hint = "", error = "", name = "", type = "text",
  autocomplete = "off", hideLabel = false, attrs = {} }) {
  const id = nextId("f"), hintId = hint ? `${id}-hint` : null, errId = error ? `${id}-err` : null;
  const control = h(multiline ? "textarea.input.input--area" : "input.input", {
    id, name: name || null, placeholder: placeholder || null, autocomplete,
    type: multiline ? null : type, rows: multiline ? 3 : null,
    aria: { describedby: [hintId, errId].filter(Boolean).join(" ") || null, invalid: error ? "true" : null }, ...attrs,
  });
  control.value = value;
  return h("div.field", {},
    h("label.field__label", { for: id, class: hideLabel ? "visually-hidden" : "", text: label }),
    hint && h("p.field__hint", { id: hintId, text: hint }),
    control,
    error && h("p.field__error", { id: errId }, icon("alert-triangle"), h("span", { text: error })));
}

/** Details disclosure (native <details>): numbers and internals live here, closed by default. */
export function disclosure(summary, ...content) {
  return h("details.disclosure", {},
    h("summary.disclosure__summary", {}, h("span", { text: summary }), icon("chevron")),
    h("div.disclosure__body", {}, ...content));
}

/** A definition list of [term, value] pairs (used inside Details). */
export function facts(pairs) {
  return h("dl.facts", {}, pairs.map(([k, v]) => [h("dt", { text: k }), h("dd.t-num", { text: v })]));
}

/** A segmented choice (a group of toggle buttons, one pressed): options [{value, label, iconName}]. */
export function segmented({ label, options, value, onChange = null }) {
  const group = h("div.segmented", { role: "group", aria: { label } });
  for (const o of options) {
    const b = h("button.segmented__item", {
      type: "button", aria: { pressed: String(o.value === value) }, dataset: { value: o.value },
      on: { click: () => {
        for (const x of group.children) x.setAttribute("aria-pressed", String(x === b));
        if (onChange) onChange(o.value);
      } },
    }, o.iconName && icon(o.iconName), h("span", { text: o.label }));
    group.append(b);
  }
  return group;
}
