// Rule composer (sections 3 and 10): template cards first, then text + mic, then the interpretation card with tappable parts,
// the level and its consequence, then Save. Voice sheet: listening, live transcript, Stop.
import { h, icon, openModal, nextId } from "../lib/dom.js";
import { levelConsequence } from "../lib/format.js";
import { button, iconButton, field } from "./controls.js";
import { levelChip, inlineError } from "./status.js";

/** A template card: pack, the rule sentence, and its evidence line ("Tested on 40 clips: ..."). */
export function templateCard({ pack, sentence, evidence = "", level = "notice", onPick = null }) {
  return h("button.template-card", { type: "button", on: onPick ? { click: onPick } : null },
    h("span.template-card__pack.t-caption", { text: pack }),
    h("span.template-card__sentence", { text: sentence }),
    h("span.template-card__foot", {}, levelChip(level), evidence && h("span.t-small.t-muted", { text: evidence })));
}

/** The interpretation: the confirmation sentence with one button per part (what, where, when, who) + the level with its consequence.
 * parts: [{key, label, value}]. state: "ready" | "loading" | "question" | "unsupported". */
export function interpretationCard({ parts = [], level = "notice", state = "ready", question = null, unsupported = "", idleWarning = false,
  onEditPart = null, onSave = null, onLevel = null, onChoose = null } = {}) {
  const id = nextId("interp");
  if (state === "loading") {
    return h("section.card.interp.is-loading", { aria: { busy: "true", label: "Reading the rule" } },
      h("p.t-muted", { role: "status", text: "Reading the rule…" }),
      h("div.cluster", {}, h("span.skeleton.skeleton--chip"), h("span.skeleton.skeleton--chip"), h("span.skeleton.skeleton--chip")));
  }
  if (state === "unsupported") {
    return h("section.card.interp.interp--unsupported", { aria: { labelledby: id } },
      h("h3", { id, text: "This cannot be watched for yet" }),
      h("p", { text: unsupported }),
      button({ label: "Change the words", iconName: "undo", variant: "secondary", on: onEditPart && (() => onEditPart("text")) }));
  }
  const sentence = h("p.interp__sentence", {},
    h("span.interp__lead", { text: "I will tell you when " }),
    parts.map((p, i) => [
      h("button.part", { type: "button", dataset: { part: p.key }, aria: { label: `${p.label}: ${p.value}. Change` },
        on: onEditPart ? { click: () => onEditPart(p.key) } : null },
      h("span.part__label.t-caption", { text: p.label }), h("span.part__value", { text: p.value })),
      i < parts.length - 1 ? " " : "",
    ]));
  const levelBtn = (lv) => h("button.level-pick", { type: "button", aria: { pressed: String(level === lv) }, on: onLevel ? { click: () => onLevel(lv) } : null },
    levelChip(lv));
  return h("section.card.interp", { aria: { labelledby: id } },
    h("h3.visually-hidden", { id, text: "What will be watched" }),
    sentence,
    state === "question" && question && h("div.interp__question", { role: "group", aria: { label: question.text } },
      h("p.t-strong", { text: question.text }),
      h("div.cluster", {}, question.choices.map((c) => button({ label: c, variant: "secondary", on: onChoose && (() => onChoose(c)) })))),
    h("div.interp__level", {},
      h("p.t-small.t-strong", { text: "How to tell you" }),
      h("div.cluster", { role: "group", aria: { label: "Alert level" } }, levelBtn("urgent"), levelBtn("notice")),
      h("p.interp__consequence.t-small", {}, icon("info"), h("span", { text: levelConsequence(level) }))),
    idleWarning && h("p.interp__warning.t-small", {}, icon("alert-triangle"),
      h("span", { text: "Idle sleep is on: while it sleeps, nothing is watched. Urgent rules need it off." })),
    h("div.cluster.cluster--end", {},
      button({ label: "Save rule", iconName: "check", variant: "primary", disabled: state === "question", on: onSave })));
}

/** The composer: template cards, then "Tell me when ..." with mic and Check, then the interpretation card (or an error).
 * state: "empty" | "typed" | "interpreted" | "error". */
export function composer({ templates = [], text = "", state = "empty", interpretation = null, error = "", onMic = null, onCheck = null } = {}) {
  const input = field({ label: "Tell me when ...", multiline: true, value: text, placeholder: "Tell me when Dad is on the floor in the living room",
    hint: "Say it the way you would tell a neighbour. Nothing is added until you save." });
  return h("section.composer.stack", { aria: { label: "Add something to watch" } },
    state === "empty" && templates.length > 0 && h("div.stack.stack--tight", {},
      h("h3", { text: "Start from a common rule" }),
      h("div.grid.template-grid", {}, templates.map((t) => templateCard(t)))),
    h("div.composer__input", {},
      input,
      h("div.cluster", {},
        button({ label: "Speak", iconName: "mic", variant: "secondary", on: onMic }),
        button({ label: "Check", iconName: "send", variant: state === "interpreted" ? "secondary" : "primary", disabled: !text, on: onCheck }))),
    state === "error" && inlineError({ text: error || "That could not be read. Try shorter words, like \"tell me when the door opens\".", actionLabel: "" }),
    state === "interpreted" && interpretation && interpretationCard(interpretation));
}

/** Voice sheet: listening indicator, live transcript, Stop. state: "listening" | "hearing" | "done" | "blocked" | "error". */
export function voiceSheet({ state = "listening", transcript = "", inline = false, onStop = null, onUse = null, onRetry = null } = {}) {
  const titleId = nextId("voice");
  const title = { listening: "Listening", hearing: "Listening", done: "Is this right?", blocked: "Microphone is blocked", error: "Could not hear that" }[state] || "Voice";
  const body = state === "blocked"
    ? h("p", { text: "Allow the microphone for this site in the browser settings, then try again. Typing works too." })
    : h("p.voice__transcript", { aria: { live: "polite" }, class: transcript ? "" : "t-muted",
      text: transcript || "Say what to watch for, for example \"tell me when Mum gets up at night\"." });
  const actions = {
    listening: [button({ label: "Stop", iconName: "stop", variant: "primary", block: true, on: onStop })],
    hearing: [button({ label: "Stop", iconName: "stop", variant: "primary", block: true, on: onStop })],
    done: [button({ label: "Use these words", iconName: "check", variant: "primary", block: true, on: onUse }),
      button({ label: "Say it again", iconName: "mic", variant: "quiet", block: true, on: onRetry })],
    blocked: [button({ label: "Try again", iconName: "refresh", variant: "primary", block: true, on: onRetry })],
    error: [button({ label: "Try again", iconName: "refresh", variant: "primary", block: true, on: onRetry })],
  }[state];
  const sheet = h(inline ? "div.sheet.sheet--inline.voice" : "dialog.sheet.voice", { aria: { labelledby: titleId }, dataset: { state } },
    h("div.sheet__head", {}, h("h2.sheet__title.grow", { id: titleId, text: title }),
      !inline && iconButton({ iconName: "x", label: "Close", on: () => sheet.close() })),
    h("div.sheet__body.stack", {},
      h("div.voice__meter", { class: state === "listening" || state === "hearing" ? "is-active" : "", aria: { hidden: "true" } },
        icon(state === "blocked" || state === "error" ? "x" : "mic")),
      body,
      h("div.stack.stack--tight", {}, actions)));
  sheet.present = () => openModal(sheet);
  return sheet;
}
