// Ask bar (Home: one input for rules and questions), answer card (with counts and their times), digest card, person card.
import { h, icon, nextId } from "../lib/dom.js";
import { clock, countLine } from "../lib/format.js";
import { button, iconButton } from "./controls.js";

/** One input: "Tell me when ... or ask a question", mic and Send. state: "idle" | "sending" | "offline". */
export function askBar({ value = "", state = "idle", onSend = null, onMic = null } = {}) {
  const id = nextId("ask");
  const input = h("input.input.ask__input", { id, type: "text", autocomplete: "off", placeholder: "Tell me when ... or ask a question",
    disabled: state !== "idle", enterkeyhint: "send" });
  input.value = value;
  const form = h("form.ask", { role: "search", aria: { label: "Tell or ask", busy: state === "sending" ? "true" : null },
    on: { submit: (e) => { e.preventDefault(); if (onSend && input.value.trim()) onSend(input.value.trim()); } } },
    h("label.visually-hidden", { for: id, text: "Tell me when ... or ask a question" }),
    input,
    iconButton({ iconName: "mic", label: "Speak", on: onMic, disabled: state !== "idle" }),
    h("button.btn.btn--icon.btn--primary", { type: "submit", aria: { label: state === "sending" ? "Sending" : "Send" }, title: "Send",
      disabled: state !== "idle" }, icon("send")));
  if (state === "offline") return h("div.stack.stack--tight", {}, form, h("p.t-small.t-muted.ask__hint", { text: "Asking works again when the service is reachable." }));
  if (state === "sending") return h("div.stack.stack--tight", {}, form, h("p.t-small.t-muted.ask__hint", { role: "status", text: "Looking through today…" }));
  return form;
}

/** Answer card. answer: {question, text, times (epoch s), clips, state: "answered" | "none" | "loading" | "error"}. */
export function answerCard({ question, text = "", times = null, clips = 0, state = "answered", onTime = null, onRetry = null } = {}) {
  const head = h("p.answer__q.t-small.t-muted", {}, icon("question"), h("span", { text: `You asked: ${question}` }));
  if (state === "loading") {
    return h("article.card.answer.is-loading", { aria: { busy: "true" } }, head,
      h("span.skeleton.skeleton--line"), h("span.skeleton.skeleton--line.skeleton--short"));
  }
  if (state === "error") {
    return h("article.card.answer", {}, head, h("p", { text: "The answer could not be found: the history did not load." }),
      button({ label: "Ask again", iconName: "refresh", variant: "secondary", on: onRetry }));
  }
  return h("article.card.answer", { dataset: { state } },
    head,
    h("p.answer__text", { text: state === "none" ? text || "Not seen today." : text }),
    times && times.length > 0 && h("div.stack.stack--tight", {},
      h("p.t-small.t-strong", { text: countLine(times) }),
      h("div.cluster", { role: "list", aria: { label: "Times, open the clip" } }, times.map((t) => h("span", { role: "listitem" },
        h("button.chip.chip--primary.chip--action", { type: "button", on: onTime ? { click: () => onTime(t) } : null, aria: { label: `Open the clip at ${clock(t)}` } },
          icon("play"), h("span.t-num", { text: clock(t) })))))),
    clips > 0 && h("p.t-small.t-muted", { text: `Based on ${clips} ${clips === 1 ? "clip" : "clips"}. Open a time to check.` }));
}

/** Digest card: the first card of each day in Alerts. items: [{iconName, text}]. kind: "day" | "week". */
export function digestCard({ title = "Today so far", items = [], kind = "day", empty = false } = {}) {
  return h(`article.card.digest.digest--${kind}`, {},
    h("div.cluster", {}, h("span.digest__mark", {}, icon(kind === "week" ? "activity" : "dot")), h("h3", { text: title })),
    empty ? h("p.t-muted", { text: "Nothing happened yet today. All quiet." })
      : h("ul.digest__list", {}, items.map((it) => h("li", {}, icon(it.iconName || "dot"), h("span", { text: it.text })))));
}

/** Person card with consent. consent: "given" | "pending" | "none" | "visitor". */
export function personCard({ name = "", consent = "none", by = "", date = "", onRevoke = null, onAsk = null, onName = null } = {}) {
  const lines = {
    given: { text: `Named with ${by}'s consent on ${date}`, iconName: "check", tone: "ok" },
    pending: { text: "Waiting for consent. The name is not used until it is given.", iconName: "clock", tone: "notice" },
    none: { text: "Not named. Shown as \"a person\".", iconName: "person", tone: "offline" },
    visitor: { text: "Visitor. Visitors are never named.", iconName: "lock", tone: "offline" },
  }[consent];
  const action = {
    given: button({ label: "Forget this name", iconName: "trash", variant: "quiet", className: "btn--danger-quiet", on: onRevoke }),
    pending: button({ label: "Ask again", iconName: "refresh", variant: "secondary", on: onAsk }),
    none: button({ label: "Name this person", iconName: "plus", variant: "secondary", on: onName }),
    visitor: null,
  }[consent];
  const shown = consent === "given" ? name : consent === "pending" ? `${name} (not used yet)` : consent === "visitor" ? "Visitor" : "A person";
  return h("article.card.person", { dataset: { consent } },
    h("span.person__avatar", { aria: { hidden: "true" } }, consent === "given" ? h("span", { text: name.slice(0, 1).toUpperCase() }) : icon("person")),
    h("div.grow.stack.stack--tight", {},
      h("h3", { text: shown }),
      h(`p.person__consent.t-small.tone--${lines.tone}`, {}, icon(lines.iconName), h("span", { text: lines.text }))),
    action);
}
