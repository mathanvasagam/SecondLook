// Activity: event row, clip player, Right / Wrong pair, event sheet (section 3: clip first, one "why", the rule, numbers under Details).
import { h, icon, openModal, nextId } from "../lib/dom.js";
import { clock, certainty } from "../lib/format.js";
import { button, iconButton, field, disclosure, facts } from "./controls.js";
import { levelChip, certaintyLabel } from "./status.js";

const RATING = {
  right: { text: "Rated right", iconName: "check" },
  wrong: { text: "Rated wrong", iconName: "x" },
  none: { text: "Not rated", iconName: "question" },
};

/** One timeline row: thumbnail, one-line sentence, time and camera, level chip, certainty words, rating state. */
export function eventRow(ev, { onOpen = null } = {}) {
  const c = certainty(ev.confirm, ev.what);
  const r = RATING[ev.rating || "none"];
  return h("li.event-row", { dataset: { level: ev.level } },
    h("button.event-row__btn", { type: "button", on: onOpen ? { click: onOpen } : null },
      h("span.event-row__thumb.is-media", {}, ev.thumb ? h("img", { src: ev.thumb, alt: "" }) : icon("play")),
      h("span.event-row__main", {},
        h("span.event-row__title", { text: ev.sentence || c.text }),
        h("span.event-row__meta.t-small.t-muted", { text: `${clock(ev.t)} · ${ev.camera}` }),
        h("span.event-row__chips", {}, levelChip(ev.level), ev.sentence && certaintyLabel(ev.confirm, ""),
          h(`span.rating.rating--${ev.rating || "none"}`, {}, icon(r.iconName), h("span", { text: r.text })))),
      h("span.event-row__chev", {}, icon("chevron"))));
}

/** Clip player: frames (image URLs, or a count for placeholders), play / pause, step one frame, a position slider. */
export function clipPlayer({ frames = 12, fps = 4, label = "Clip" } = {}) {
  const list = Array.isArray(frames) ? frames : Array.from({ length: frames }, () => null);
  const n = list.length;
  let i = 0, timer = null;
  const img = h("img.clip__img", { alt: "" });
  const ph = h("div.clip__placeholder", {}, h("span.clip__figure", {}, icon("person")));
  const counter = h("span.clip__count.t-num.t-small", { aria: { live: "off" } });
  const slider = h("input.clip__slider", { type: "range", min: 0, max: Math.max(0, n - 1), step: 1, aria: { label: "Position in the clip" } });
  const playBtn = iconButton({ iconName: "play", label: "Play", variant: "on-media" });
  const show = (k) => {
    i = Math.max(0, Math.min(n - 1, k));
    if (list[i]) { img.src = list[i]; img.hidden = false; ph.hidden = true; } else { img.hidden = true; ph.hidden = false; }
    ph.style.setProperty("--pos", n > 1 ? String(i / (n - 1)) : "0");
    slider.value = String(i);
    counter.textContent = `Frame ${i + 1} of ${n}`;
  };
  const setPlaying = (on) => {
    if (on && !timer) timer = setInterval(() => { if (i >= n - 1) setPlaying(false); else show(i + 1); }, 1000 / fps);
    if (!on && timer) { clearInterval(timer); timer = null; }
    playBtn.setAttribute("aria-label", on ? "Pause" : "Play");
    playBtn.title = on ? "Pause" : "Play";
    playBtn.querySelector("use").setAttribute("href", playBtn.querySelector("use").getAttribute("href").replace(/#.*/, on ? "#pause" : "#play"));
  };
  playBtn.addEventListener("click", () => { if (!timer && i >= n - 1) show(0); setPlaying(!timer); });
  slider.addEventListener("input", () => { setPlaying(false); show(Number(slider.value)); });
  const el = h("figure.clip", { aria: { label } },
    h("div.clip__stage.is-media", {}, img, ph),
    h("figcaption.clip__controls", {},
      playBtn,
      iconButton({ iconName: "step-back", label: "Previous frame", variant: "on-media", on: () => { setPlaying(false); show(i - 1); } }),
      iconButton({ iconName: "step-forward", label: "Next frame", variant: "on-media", on: () => { setPlaying(false); show(i + 1); } }),
      slider, counter));
  img.hidden = true;
  show(0);
  el.stop = () => setPlaying(false);
  return el;
}

/** Right / Wrong pair; Wrong reveals "What was it?". value: null | "right" | "wrong". */
export function rightWrong({ value = null, onRate = null, whatWasIt = "" } = {}) {
  const what = field({ label: "What was it?", placeholder: "For example: sitting down", value: whatWasIt });
  what.hidden = value !== "wrong";
  const mk = (v, label, iconName) => h(`button.rate.rate--${v}`, {
    type: "button", aria: { pressed: String(value === v) },
    on: { click: () => {
      value = v;
      for (const b of el.querySelectorAll(".rate")) b.setAttribute("aria-pressed", String(b.classList.contains(`rate--${v}`)));
      what.hidden = v !== "wrong";
      if (onRate) onRate(v);
    } },
  }, icon(iconName), h("span", { text: label }));
  const el = h("div.right-wrong", {},
    h("p.t-subheading", { text: "Was this right?" }),
    h("div.right-wrong__pair", { role: "group", aria: { label: "Was this right?" } }, mk("right", "Right", "check"), mk("wrong", "Wrong", "x")),
    what);
  return el;
}

/** Event sheet (a modal bottom sheet on phones, a centred panel on wide screens). Returns the <dialog>; call `present()`. */
export function eventSheet(ev, { inline = false, onClose = null } = {}) {
  const titleId = nextId("sheet");
  const c = certainty(ev.confirm, ev.what);
  const player = clipPlayer({ frames: ev.frames || 12, label: `Clip: ${c.text}` });
  const closeBtn = iconButton({ iconName: "x", label: "Close", on: () => { player.stop(); if (!inline) sheet.close(); if (onClose) onClose(); } });
  const sheet = h(inline ? "div.sheet.sheet--inline" : "dialog.sheet", { aria: { labelledby: titleId } },
    h("div.sheet__head", {},
      h("div.grow", {}, h("h2.sheet__title", { id: titleId, text: c.text }),
        h("p.t-small.t-muted", { text: `${ev.camera} · ${clock(ev.t)}` })),
      closeBtn),
    h("div.sheet__body.stack", {},
      player,
      h("div.cluster", {}, levelChip(ev.level)),
      ev.why && h("div.why", {}, h("h3", { text: "Why" }), h("p", { text: ev.why })),
      ev.rule && h("p.rule-quote", {}, icon("rules"), h("span", { text: ev.rule })),
      rightWrong({ value: ev.rating || null }),
      field({ label: "Note (optional)", multiline: true, placeholder: "Anything to remember about this" }),
      disclosure("Details", facts(ev.details || [])),
      h("div.sheet__foot", {}, button({ label: "Done", variant: "primary", block: true, on: () => closeBtn.click() }))));
  if (!inline) sheet.addEventListener("close", () => player.stop());
  sheet.present = () => openModal(sheet);
  return sheet;
}
