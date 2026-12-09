// "Which one?" (follow without a tap, watch/auto_select.py): when the words fit more than one person, the service asks once, in words.
// It is answered in words (spoken or typed: "the one on the left", "P2") or by choosing a picture here. Each candidate shows a live picture
// of them (focus/crop.jpg?track=<id>).
import { h, openModal } from "../lib/dom.js";
import { camQs } from "../lib/model.js";
import { button, iconButton } from "./controls.js";

/** The question card. ask: {say, cam, candidates: [{trackId, label, pos}]}; onAnswered() after a choice was sent. */
export function askCard(ask, { api, toast = () => {}, onAnswered = () => {} } = {}) {
  const cam = ask.cam || 0;
  // the server keeps the question 120 s: within it the answer ("P2", "the one on the right"); later a plain follow of that person
  const fresh = () => Date.now() / 1000 - (ask.at || 0) < 110;
  const answer = async (c) => {
    const text = fresh() ? c.label || `the one ${c.pos.split(" ").pop()}` : c.label ? `follow ${c.label}` : null;
    if (!text) { toast("That question has expired. Say it again."); return; }
    try { await api.live(`instruct?${camQs(cam)}`, { body: { text } }); onAnswered(c); }
    catch (e) { toast(api.explain(e, "Answering")); }
  };
  return h("section.card.interp.stack", { aria: { live: "polite" } },
    h("p.interp__sentence", { text: ask.say }),
    h("div.cluster", {}, ask.candidates.map((c) => h("div.stack.stack--tight.ask-cand", {},
      h("img.follow-pic", { src: api.liveUrl(`focus/crop.jpg?track=${encodeURIComponent(c.trackId)}&${camQs(cam)}&v=${Date.now()}`),
        alt: `${c.label || "Person"} ${c.pos}` }),
      h("p.t-small", { text: `${c.label || "Person"}, ${c.pos}` }),
      button({ label: "This one", variant: "secondary", on: () => answer(c) })))),
    h("p.t-small.t-muted", { text: "Or just say it, for example “the one on the left”." }));
}

/** The question as a sheet of its own (a spoken instruction, or one sent from outside the composer). */
export function openAsk(api, ask, toast = () => {}) {
  if (!ask || !ask.candidates || !ask.candidates.length) return null;
  const sheet = h("dialog.sheet", { aria: { label: "Which one?" } },
    h("div.sheet__head", {}, h("h2.sheet__title.grow", { text: "Which one?" }), iconButton({ iconName: "x", label: "Close", on: () => sheet.close() })),
    h("div.sheet__body.stack", {}, askCard(ask, { api, toast, onAnswered: () => sheet.close() })));
  sheet.addEventListener("close", () => sheet.remove(), { once: true });
  openModal(sheet);
  return sheet;
}
