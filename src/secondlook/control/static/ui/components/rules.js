// Rule card (section 3, Rules): the rule as a sentence, its conditions, level, sensitivity, last alert, snooze, remove.
import { h, icon, nextId } from "../lib/dom.js";
import { levelFromRule, relTime } from "../lib/format.js";
import { button, chip } from "./controls.js";
import { levelChip } from "./status.js";

const SNOOZE = [["30m", "30 min"], ["2h", "2 hours"], ["tomorrow", "Until tomorrow"]];

/** rule: {sentence, when, where, who, hold, level, sensitivity, lastAlert, snoozedUntil, blockedBy, removed}.
 * States: active, snoozed (with Resume), blocked (camera offline), removed (restorable), loading. */
export function ruleCard(rule, { now = 0, onSnooze = null, onResume = null, onRemove = null, onRestore = null, onEdit = null, loading = false,
  tiers = null, onTier = null, snooze = true } = {}) {
  if (loading) {
    return h("article.card.rule-card.is-loading", { aria: { busy: "true", label: "Loading rule" } },
      h("span.skeleton.skeleton--line"), h("span.skeleton.skeleton--line.skeleton--short"), h("span.skeleton.skeleton--chip"));
  }
  if (rule.removed) {
    return h("article.card.rule-card.is-removed", {},
      h("p.t-muted", {}, h("span", { text: "Removed: " }), h("span", { text: rule.sentence })),
      button({ label: "Restore", iconName: "undo", variant: "secondary", on: onRestore }));
  }
  const level = levelFromRule(rule);
  const conds = [
    rule.when && chip({ text: rule.when, iconName: "clock" }),
    rule.where && chip({ text: rule.where, iconName: "zone" }),
    rule.who && chip({ text: rule.who, iconName: "person" }),
    rule.hold && chip({ text: rule.hold, iconName: "clock" }),
  ];
  const menuId = nextId("snooze");
  const snoozeMenu = h("details.menu", {},
    h("summary.btn.btn--quiet", { aria: { controls: menuId } }, icon("clock"), h("span", { text: "Snooze" })),
    h("div.menu__list", { id: menuId, role: "group", aria: { label: "Snooze for" } },
      SNOOZE.map(([id, label]) => h("button.menu__item", { type: "button", on: { click: (e) => { e.target.closest("details").open = false; if (onSnooze) onSnooze(id); } } },
        h("span", { text: label })))));
  return h(`article.card.rule-card`, { class: [rule.snoozedUntil && "is-snoozed", rule.blockedBy && "is-blocked"].filter(Boolean).join(" "), dataset: { level } },
    h("div.rule-card__head", {},
      h("h3.rule-card__sentence", {}, h("button.rule-card__edit", { type: "button", on: onEdit ? { click: onEdit } : null }, h("span", { text: rule.sentence }))),
      levelChip(level)),
    h("div.cluster", {}, conds),
    tiers ? sensitivityPick(rule, tiers, onTier) : null,
    h("p.t-small.t-muted", { text: `${tiers ? "" : `Sensitivity: ${rule.sensitivity || "Normal"} · `}${rule.lastAlert ? `Last alert ${relTime(rule.lastAlert, now)}` : "No alerts yet"}` }),
    rule.blockedBy && h("p.rule-card__note.rule-card__note--notice", {}, icon("wifi-off"), h("span", { text: rule.blockedBy })),
    rule.snoozedUntil && h("p.rule-card__note", {}, icon("clock"), h("span", { text: `Snoozed until ${rule.snoozedUntil}` })),
    h("div.cluster.rule-card__actions", {},
      rule.snoozedUntil ? button({ label: "Resume now", iconName: "play", variant: "quiet", on: onResume }) : snooze && snoozeMenu,
      button({ label: "Remove", iconName: "trash", variant: "quiet", className: "btn--danger-quiet", on: onRemove })));
}

/** "How sensitive": a select of the rule's tiers ([[value, label]]); onTier(value) when it changes. */
function sensitivityPick(rule, tiers, onTier) {
  const id = nextId("tier");
  const sel = h("select.input.select", { id, on: onTier ? { change: () => onTier(sel.value) } : null },
    tiers.map(([v, label]) => h("option", { value: v, text: label })));
  sel.value = rule.tier || "balanced";
  return h("div.field.field--inline", {}, h("label.field__label", { for: id, text: "How sensitive" }), sel);
}
