// Main navigation: four destinations; a bottom bar below 720 px and a side rail from 720 px (the same element, base.css).
import { h, icon } from "../lib/dom.js";

export const DESTINATIONS = [
  { id: "home", label: "Home", iconName: "home" },
  { id: "activity", label: "Alerts", iconName: "activity" },
  { id: "rules", label: "Watch list", iconName: "rules" },
  { id: "settings", label: "Settings", iconName: "settings" },
];

/** current: destination id; badges: {home: 2} shows the unresolved-alert count; hrefBase builds "#home"; rail forces the side rail form (else the shell's breakpoint decides). */
export function navBar({ current = "home", badges = {}, hrefBase = "#", rail = false } = {}) {
  return h("nav.nav", { class: rail ? "nav--rail" : "", aria: { label: "Main" } },
    h("ul.nav__list", {}, DESTINATIONS.map((d) => {
      const n = badges[d.id] || 0;
      return h("li", {},
        h("a.nav__item", { href: `${hrefBase}${d.id}`, aria: { current: d.id === current ? "page" : null } },
          h("span.nav__icon", {}, icon(d.iconName),
            n > 0 && h("span.nav__badge", { aria: { hidden: "true" }, text: n > 9 ? "9+" : String(n) })),
          h("span.nav__label", { text: d.label }),
          n > 0 && h("span.visually-hidden", { text: `, ${n} unresolved ${n === 1 ? "alert" : "alerts"}` })));
    })));
}
