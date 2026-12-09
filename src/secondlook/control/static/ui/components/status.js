// Status components: level chip, certainty label, lifecycle status banner, app bar, offline banner, inline error.
import { h, icon } from "../lib/dom.js";
import { LEVELS, certainty } from "../lib/format.js";
import { button, iconButton } from "./controls.js";

/** Level chip: icon + word + colour (never colour alone). level: urgent | notice | info | unsure. */
export function levelChip(level, { solid = false } = {}) {
  const l = LEVELS[level] || LEVELS.unsure;
  return h(`span.chip.level.chip--${l.tone}`, { class: solid ? "chip--solid" : "", dataset: { level } },
    icon(l.icon), h("span", { text: l.word }));
}

/** Certainty in words (section 4): "Looks like a fall", "Probably a fall", "Possibly a fall - please check". */
export function certaintyLabel(confirm, what = "") {
  const c = certainty(confirm, what);
  return h(`span.certainty.certainty--${c.key}`, { dataset: { certainty: c.key } },
    h("span.certainty__bars", { aria: { hidden: "true" } }, h("i"), h("i"), h("i")),
    h("span", { text: c.text }));
}

/** The lifecycle banner (section 10) from `lifecycle()` in lib/format.js. One primary action (a filled button); Starting shows step progress.
 * onAction(id) is called with the action id. No live region of its own: the app shell keeps one persistent region (#banner-status)
 * and writes a changed state there, so re-drawing the banner never re-announces it. */
export function statusBanner(b, { onAction = null } = {}) {
  const el = h(`div.banner.banner--${b.tone}`, { dataset: { state: b.state } },
    h("span.banner__icon", {}, icon(b.icon)),
    h("div.banner__body", {},
      h("p.banner__text", { text: b.text }),
      b.progress && h("div.banner__progress", {},
        h("progress", { max: b.progress.steps, value: b.progress.step, aria: { label: "Starting" } }),
        h("span.t-small", { text: `Step ${b.progress.step} of ${b.progress.steps}` }))),
    b.action && button({ label: b.action.label, variant: "primary", className: "banner__action", on: () => onAction && onAction(b.action.id) }));
  return h("section.banner-box", { aria: { label: "Service status" } }, el);
}

/** App bar: place name, overflow menu, and the status banner under it. */
export function appBar({ title = "SecondLook", banner = null, onAction = null, onMenu = null } = {}) {
  return h("header.appbar", {},
    h("div.appbar__row", {},
      h("span.appbar__mark", { aria: { hidden: "true" } }, icon("camera")),
      h("h1.appbar__title", { text: title }),
      iconButton({ iconName: "more", label: "More options", on: onMenu })),
    banner && statusBanner(banner, { onAction }));
}

/** The browser has no network (different from "Can't reach the service"). Announced through the shell's #banner-status. */
export function offlineBanner({ since = "", onRetry = null } = {}) {
  return h("div.offline-banner", {},
    icon("wifi-off"),
    h("p.grow", { text: since ? `This device is offline. Showing what was loaded at ${since}.` : "This device is offline." }),
    button({ label: "Retry", iconName: "refresh", variant: "quiet", on: onRetry }));
}

/** Inline error: what went wrong in plain words and the next step. */
export function inlineError({ text, actionLabel = "Try again", onAction = null }) {
  return h("div.inline-error", { role: "alert" },
    icon("alert-triangle"),
    h("p.grow", { text }),
    actionLabel && button({ label: actionLabel, variant: "quiet", iconName: "refresh", on: onAction }));
}
