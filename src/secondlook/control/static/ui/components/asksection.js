// The "Tell me when ... or ask a question" bar with its answer, shared by Home and the Live view: a question is answered from what was
// seen (memory/ask), anything else opens the confirm card of a new rule (or a follow: "track the man in red").
import { h } from "../lib/dom.js";
import { looksLikeQuestion, answerView } from "../lib/model.js";
import { askBar, answerCard } from "./ask.js";
import { voiceAvailable, speak } from "../voice.js";

/** -> {el, render}. render() again when the watching state changes (asking needs the watching service). */
export function askSection(ctx) {
  const { store, api } = ctx;
  const askSlot = h("div");
  const answerSlot = h("div.stack", { aria: { live: "polite" } });
  const el = h("section.section.ask-section", { aria: { label: "Tell or ask" } }, askSlot, answerSlot);
  const ready = () => store.get().status?.live?.state === "ready";
  let askState = "idle", last = "";
  function render() {
    const off = !ready();
    const st = off ? "offline" : askState;
    const key = `${st}|${voiceAvailable(ctx)}`;
    if (key === last) return;
    last = key;
    const bar = askBar({ state: st, onSend: send, onMic: voiceAvailable(ctx) ? () => speak(ctx, (t) => send(t)) : null });
    const mic = bar.querySelector('[aria-label="Speak"]');
    if (mic && !voiceAvailable(ctx)) mic.hidden = true;
    el.hidden = off;
    askSlot.replaceChildren(bar);
  }
  async function send(text) {
    if (looksLikeQuestion(text)) {
      askState = "sending"; render();
      answerSlot.replaceChildren(answerCard({ question: text, state: "loading" }));
      try {
        const res = await api.live("memory/ask", { body: { text, tz_offset_min: -new Date().getTimezoneOffset() }, timeoutMs: 60000 });
        answerSlot.replaceChildren(answerCard({ ...answerView(text, res), onTime: () => ctx.go("#/activity") }));
      } catch (e) {
        answerSlot.replaceChildren(answerCard({ question: text, state: "error", onRetry: () => send(text) }));
      }
      askState = "idle"; render();
      return;
    }
    const mod = await import("../views/rules.js");
    mod.openComposer(ctx, { text });
  }
  render();
  return { el, render };
}
