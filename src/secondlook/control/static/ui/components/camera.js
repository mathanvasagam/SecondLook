// Camera tile and picture badge (sections 2.8, 2.9 and 6): never an old picture shown as live; watching state always visible.
import { h, icon } from "../lib/dom.js";
import { pictureBadge } from "../lib/format.js";
import { button, chip } from "./controls.js";

const WATCH = {
  watching: { text: "Watching", iconName: "camera", tone: "ok" },
  paused: { text: "Paused", iconName: "pause", tone: "notice" },
  privacy: { text: "Privacy on", iconName: "eye-off", tone: "offline" },
  off: { text: "Not watching", iconName: "wifi-off", tone: "offline" },
};

const BADGE_ICON = { live: "dot", delayed: "clock", stale: "clock", offline: "wifi-off", none: "camera" };

/** Badge on the picture: Live / Delayed N s / Last image N min ago / Offline since HH:MM. */
export function pictureBadgeEl(badge) {
  const iconName = BADGE_ICON[badge.kind];
  return h(`span.badge.badge--${badge.kind}`, { dataset: { kind: badge.kind } }, icon(iconName), h("span", { text: badge.text }));
}

/** Watching / Paused / Privacy chip; `detail` adds e.g. "until 15:00". */
export function watchChip(state, detail = "") {
  const w = WATCH[state] || WATCH.watching;
  return chip({ text: detail ? `${w.text} ${detail}` : w.text, iconName: w.iconName, tone: w.tone });
}

/** Camera tile. props: {name, ageS, offlineSince, watch, watchDetail, src, loading, onOpen, onRetry}.
 * The whole tile opens the live view; Retry (offline only) is its own button. */
export function cameraTile({ id = "", name, ageS = null, offlineSince = null, watch = "watching", watchDetail = "", src = null, loading = false,
  onOpen = null, onRetry = null } = {}) {
  if (loading) {
    return h("article.tile.is-loading", { aria: { busy: "true", label: "Loading camera" } },
      h("div.tile__media.skeleton"), h("div.tile__foot", {}, h("span.skeleton.skeleton--line"), h("span.skeleton.skeleton--chip")));
  }
  const badge = pictureBadge({ ageS, offlineSince });
  const privacy = watch === "privacy";
  const picture = src && !privacy ? h("img.tile__img", { src, alt: "" }) : h("div.tile__placeholder", {},
    icon(privacy ? "eye-off" : badge.kind === "offline" ? "wifi-off" : "camera"),
    privacy && h("span.t-small", { text: "Picture hidden" }));
  return h("article.tile", { class: badge.dim ? "is-dim" : "", dataset: { badge: badge.kind, watch, ...(id ? { cam: id } : {}) } },
    h("div.tile__media.is-media", {}, picture, !privacy && pictureBadgeEl(badge)),
    h("div.tile__foot", {},
      h("h3.tile__name", {},
        h("button.tile__open", { type: "button", on: onOpen ? { click: onOpen } : null, aria: { label: `${name}, ${privacy ? "privacy on, picture hidden" : badge.text}. Open live view` } },
          h("span", { text: name }))),
      badge.kind === "offline" ? watchChip("off") : watchChip(watch, watchDetail),
      badge.retry && button({ label: "Retry", iconName: "refresh", variant: "secondary", className: "tile__retry", on: onRetry })));
}
