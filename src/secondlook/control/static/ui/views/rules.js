// Rules (section 3): each rule as a sentence card (conditions, level, how sensitive, last alert, remove with Undo, removed rules
// restorable), New rule -> the composer (packs with their evidence, text + mic, the interpretation card, Save; the server's
// `instruction` event is the confirmation), routine checks, and the "is this P1 again?" suggestion.
import { h, icon, nextId, openModal, clear } from "../lib/dom.js";
import { levelFromRule, levelConsequence } from "../lib/format.js";
import { ruleView, TIERS, reAddText, instructionLabels, instructionSummary, cap, evidenceText, previewParts, camQs, listText, snoozeText }
  from "../lib/model.js";
import { ruleCard } from "../components/rules.js";
import { templateCard, interpretationCard } from "../components/composer.js";
import { button, iconButton, field, chip, segmented } from "../components/controls.js";
import { levelChip, inlineError } from "../components/status.js";
import { emptyState, skeleton } from "../components/feedback.js";
import { voiceAvailable, speak } from "../voice.js";
import { askCard } from "../components/which.js";
import { prefs } from "../store.js";

let previewRoute = null;      // null: not checked yet; true / false: POST instruct/preview exists
let recipes = null;

const tz = () => new Date().getTimezoneOffset();

async function hasPreview(api) {
  if (previewRoute == null) previewRoute = await api.liveHas("instruct/preview", { text: "", tz_offset_min: tz() });
  return previewRoute;
}

/** The composer in a sheet. text: start with these words; pack: show this recipe pack first. The rule goes to the camera slot chosen
 * in the watch list (store `cam`). */
export async function openComposer(ctx, { text = "", pack = "" } = {}) {
  const { api, store, actions } = ctx;
  const cam = store.get().cam || 0;
  const titleId = nextId("composer");
  const body = h("div.sheet__body.stack");
  const sheet = h("dialog.sheet.composer-sheet", { aria: { labelledby: titleId } },
    h("div.sheet__head", {}, h("h2.sheet__title.grow", { id: titleId, text: "Add something to watch" }), iconButton({ iconName: "x", label: "Close", on: () => sheet.close() })),
    body);
  let unsub = null;
  sheet.addEventListener("close", () => { if (unsub) unsub(); sheet.remove(); }, { once: true });

  const input = field({ label: "Tell me when ...", multiline: true, value: text, placeholder: "Tell me when Dad is on the floor in the living room",
    hint: "Say it the way you would tell a neighbour. Nothing is added until you save." });
  const ta = input.querySelector("textarea");
  const packBox = h("div.stack.stack--tight");
  const interpBox = h("div", { aria: { live: "polite" } });
  let level = "notice", serverLevel = null;

  async function renderPacks() {
    if (!recipes) {
      packBox.replaceChildren(skeleton({ lines: 2, label: "Loading common rules" }));
      try { recipes = (await api.live("recipes")).recipes || []; } catch (e) { packBox.replaceChildren(); return; }
    }
    if (!recipes.length) { packBox.replaceChildren(); return; }
    let cur = recipes.find((r) => r.id === pack) || recipes[0];
    const cards = h("div.grid.template-grid");
    const show = () => {
      cards.replaceChildren(...cur.rules.map((r) => templateCard({ pack: cur.title, sentence: cap(r.instruction), level: levelFromRule({ text: r.instruction }),
        evidence: evidenceText(r.evidence),
        onPick: () => { ta.value = cap(r.instruction); check(); } })));
      addAll.querySelector("span").textContent = `Add all ${cur.rules.length} rules of ${cur.title}`;
    };
    const addAll = button({ label: "Add all", iconName: "plus", variant: "quiet", on: async () => {
      try {
        await api.live(`recipes/apply?${camQs(cam)}`, { body: { id: cur.id, tz_offset_min: tz() } });
        ctx.toast(`Adding the ${cur.title} rules. They show in the watch list in a moment.`, { tone: "ok" });
        sheet.close();
      } catch (e) { ctx.toast(api.explain(e, "Adding the pack")); }
    } });
    packBox.replaceChildren(
      h("h3", { text: "Start from a common rule" }),
      h("div.scroll-x", {}, segmented({ label: "Pack", value: cur.id, options: recipes.map((r) => ({ value: r.id, label: r.title })),
        onChange: (v) => { cur = recipes.find((r) => r.id === v); show(); } })),
      cards, h("div.cluster", {}, addAll));
    show();
  }

  async function check() {
    const t = ta.value.trim();
    if (!t) { ta.focus(); return; }
    interpBox.replaceChildren(interpretationCard({ state: "loading" }));
    let res = null;
    if (await hasPreview(api)) {      // the server's own reading (the same as Save applies), nothing added yet
      try { res = await api.live(`instruct/preview?${camQs(cam)}`, { body: { text: t, tz_offset_min: tz(), ...aboutBody(store, cam) }, timeoutMs: 60000 }); }
      catch (e) {
        if (e.status === 400 || e.status === 422) {
          interpBox.replaceChildren(interpretationCard({ state: "unsupported", unsupported: api.explain(e), onEditPart: () => ta.focus() }));
          return;
        }
      }
    }
    const p = previewParts(t, res, { names: store.get().state?.faces?.names || {} });
    level = p.level;
    serverLevel = p.serverLevel;
    if (p.mode === "question" || p.mode === "routine") {
      interpBox.replaceChildren(h("section.card.interp.stack", {},
        h("p", { text: p.mode === "question" ? "That reads as a question, not a rule. Ask it on Home: the answer shows there and in Alerts."
          : "That reads as a daily check (something that should happen by a time). Save adds it to Daily checks." }),
        h("div.cluster.cluster--end", {}, button({ label: p.mode === "question" ? "Change the words" : "Save check", variant: "primary",
          on: async () => {
            if (p.mode === "question") { ta.focus(); return; }
            interpBox.replaceChildren(h("p.t-muted", { role: "status", text: "Saving the daily check…" }));
            try {
              await api.live(`routines?${camQs(cam)}`, { body: { text: t, tz_offset_min: tz() } });
              ctx.toast("Daily check saved.", { tone: "ok" });
              ctx.announce("Daily check saved");
              sheet.close();
            } catch (e) {
              interpBox.replaceChildren(inlineError({ text: api.explain(e, "Saving the daily check"), onAction: () => check() }));
            }
          } }))));
      return;
    }
    if (p.mode === "select") {      // "track this person": a selection, not a rule
      interpBox.replaceChildren(h("section.card.interp.stack", {},
        h("p.interp__sentence", { text: res.say || "I will follow this person and outline them on the Live view." }),
        h("div.cluster.cluster--end", {}, button({ label: "Follow", iconName: "person", variant: "primary", on: () => save(t) }))));
      return;
    }
    if (p.mode === "remove") {
      interpBox.replaceChildren(h("section.card.interp.stack", {},
        h("p.interp__sentence", { text: `I will stop watching: ${listText(p.labels)}` }),
        h("div.cluster.cluster--end", {}, button({ label: "Stop watching it", iconName: "check", variant: "primary", on: () => save(t) }))));
      return;
    }
    const draw = () => {
      const idle = store.get().status?.idle_sleep?.minutes > 0;
      interpBox.replaceChildren(interpretationCard({ parts: p.parts, level, idleWarning: idle && level === "urgent",
        onEditPart: () => { ta.focus(); ta.select(); }, onLevel: (lv) => { level = lv; draw(); }, onSave: () => save(t) }));
      if (!res) interpBox.prepend(h("p.t-small.t-muted", { text: "Check the words: the rule is read when you save, then shown here." }));
    };
    draw();
    interpBox.scrollIntoView({ block: "nearest" });
  }

  async function save(t) {
    let sentAt = ctx.nowS() - 1;
    interpBox.replaceChildren(h("p.t-muted", { role: "status", text: "Saving the rule…" }));
    let waiting = null;
    const done = (ok, view) => { clearTimeout(waiting); if (unsub) { unsub(); unsub = null; } interpBox.replaceChildren(view); if (ok) ctx.announce("Rule saved"); };
    unsub = store.subscribe((st) => {
      const ev = (st.model?.instructions || []).find((e) => e.at >= sentAt);
      const err = (st.model?.planErrors || []).find((e) => e.at >= sentAt);
      const sel = (st.model?.selections || []).find((e) => e.at >= sentAt && e.selectionOnly && (e.cam ?? 0) === cam);
      const ask = (st.model?.asks || []).find((e) => e.at >= sentAt && (e.cam ?? 0) === cam);
      if (ask) {
        sentAt = ctx.nowS();      // the answer's own event closes the composer
        interpBox.replaceChildren(askCard(ask, { api, toast: ctx.toast }));
      } else if (sel && sel.waiting) {
        done(true, h("section.card.interp.stack", {}, h("p.interp__sentence", { text: sel.say }),
          h("p.t-small.t-muted", { text: "It shows under Following in the watch list until they appear." }),
          h("div.cluster.cluster--end", {}, button({ label: "Done", variant: "primary", on: () => sheet.close() }))));
      } else if (sel) {
        done(true, h("section.card.interp.stack", {},
          h("div.cluster", {}, h("img.follow-pic", { src: api.liveUrl(`focus/crop.jpg?label=${encodeURIComponent(sel.label)}&${camQs(cam)}&v=${Date.now()}`),
            alt: `The person followed as ${sel.label}` }), h("p.interp__sentence.grow", { text: sel.say })),
          h("p.t-small.t-muted", { text: "Is this the right person? It shows under Following in the watch list, with its outline on the Live view. Stop following there, or say who you meant instead." }),
          h("div.cluster.cluster--end", {},
            button({ label: "Show live", iconName: "camera", variant: "secondary", on: () => {
              const slot = (store.get().slots || []).find((c) => c.slot === cam);
              sheet.close();
              location.hash = slot ? `#/live/${encodeURIComponent(slot.id)}` : "#/live";
            } }),
            button({ label: "Done", variant: "primary", on: () => sheet.close() }))));
      } else if (ev && (ev.cam ?? 0) === cam) {
        // the level chosen on the card is kept by the service (only when it differs from the one the service read)
        const conds = ev.conditions || {};
        for (const label of instructionLabels(ev)) if (((conds[label] || {}).level ?? serverLevel) !== level) actions.setLevel(label, level, cam);
        done(true, confirmedCard(ev, level, () => sheet.close(), () => { ta.value = ""; interpBox.replaceChildren(); ta.focus(); }));
      } else if (err) {
        done(false, interpretationCard({ state: "unsupported", unsupported: err.why, onEditPart: () => ta.focus() }));
      }
    }, ["model"]);
    try {
      const r = await api.live(`instruct?${camQs(cam)}`, { body: { text: t, tz_offset_min: tz(), ...aboutBody(store, cam) } });
      if (r.kind === "question") done(false, h("p", { text: "That reads as a question. Its answer shows on Home and in Alerts." }));
      else waiting = setTimeout(() => done(true, h("div.stack", {}, h("p", { text: "Saved. It shows in the watch list in a moment." }),
        button({ label: "Done", variant: "primary", on: () => sheet.close() }))), 20000);
    } catch (e) {
      done(false, inlineError({ text: api.explain(e, "Saving the rule"), onAction: () => save(t) }));
    }
  }

  body.append(
    ...(text ? [] : [packBox]),      // native append writes `false` as text: no pack box when the composer opens with text
    h("div.composer__input", {}, input,
      h("div.cluster", {},
        voiceAvailable(ctx) && button({ label: "Speak", iconName: "mic", variant: "secondary", on: () => speak(ctx, (w) => { ta.value = w; check(); }) }),
        button({ label: "Check", iconName: "send", variant: "primary", on: check }))),
    interpBox);
  openModal(sheet, { initial: ta });
  if (!text) renderPacks(); else check();
}

/** {about: "P2"} when the page showed a person of this camera in the last 10 minutes (an alert opened): "track this person" means
 * them. Labels are per camera: another camera's person is never sent. */
function aboutBody(store, cam = 0) {
  const a = store.get().about;
  return a && /^P\d{1,2}$/.test(a.label) && (a.cam || 0) === cam && Date.now() - a.at < 10 * 60 * 1000 ? { about: a.label } : {};
}

/** The confirmation from the server's instruction event: the rules, their conditions and time notes. */
function confirmedCard(ev, level, onDone, onAnother) {
  const s = instructionSummary(ev);
  return h("section.card.interp.stack", { aria: { label: "Rule saved" } },
    h("p.t-strong.cluster", {}, icon("check"), h("span", { text: s.mode === "remove" ? "Stopped watching" : "Watching now" })),
    h("ul.stack.stack--tight.plain-list", {}, s.rules.map((r) => h("li.stack.stack--tight", {},
      h("p.interp__sentence", { text: `I will tell you when someone ${r.label.replace(/^someone\s+/i, "")}` }),
      h("div.cluster", {}, levelChip(level), r.chips.map((c) => chip({ text: c, iconName: "clock" })))))),
    s.notes.length > 0 && h("p.t-small.t-muted", { text: s.notes.join(". ") }),
    h("p.interp__consequence.t-small", {}, icon("info"), h("span", { text: levelConsequence(level) })),
    h("div.cluster.cluster--end", {}, button({ label: "Add another", variant: "secondary", on: onAnother }), button({ label: "Done", variant: "primary", on: onDone })));
}

function levelDialog(ctx, rule) {
  const titleId = nextId("lv");
  let level = rule.level;
  const note = h("p.t-small", { text: levelConsequence(level) });
  const dlg = h("dialog.dialog", { aria: { labelledby: titleId } },
    h("h2.dialog__title", { id: titleId, text: "How to tell you" }),
    h("p", { text: rule.sentence }),
    segmented({ label: "Alert level", value: level, options: [{ value: "urgent", label: "Urgent", iconName: "alert-triangle" }, { value: "notice", label: "Notice", iconName: "bell" }],
      onChange: (v) => { level = v; note.textContent = levelConsequence(v); } }),
    note,
    h("div.dialog__actions", {}, button({ label: "Cancel", variant: "secondary", on: () => dlg.close() }),
      button({ label: "Save", iconName: "check", variant: "primary", on: async () => {
        dlg.close();
        if (level !== rule.level && await ctx.actions.setLevel(rule.label, level)) ctx.toast(`${level === "urgent" ? "Urgent" : "Notice"}: saved.`, { tone: "ok" });
      } })));
  dlg.addEventListener("close", () => dlg.remove(), { once: true });
  openModal(dlg);
}

export function mount(root, ctx) {
  const { store, api } = ctx;
  const ids = { rules: nextId("rules"), routines: nextId("rt") };
  const suggestBox = h("div");
  const listBox = h("div.stack");
  const followBox = h("section.section");
  const removedBox = h("section.section");
  const routinesBox = h("section.section", { aria: { labelledby: ids.routines } });
  const camBox = h("div");
  root.append(
    h("div.cluster.cluster--between", {}, h("h1", { id: ids.rules, text: "Watch list" }),
      button({ label: "Add something to watch", iconName: "plus", variant: "primary", on: () => openComposer(ctx) })),
    camBox, suggestBox, followBox, listBox, removedBox, routinesBox);

  const ready = () => store.get().status?.live?.state === "ready";
  const cam = () => store.get().cam || 0;
  // more than one camera: the rules of one camera at a time (slot 0 comes with the events socket, the others from state?cam=<slot>)
  let lastCams = "";
  function renderCams() {
    const slots = store.get().slots || [];
    const key = JSON.stringify([slots.map((s) => [s.slot, s.name]), cam()]);
    if (key === lastCams) return;
    lastCams = key;
    camBox.replaceChildren(slots.length > 1 ? h("div.scroll-x", {}, segmented({ label: "Camera", value: cam(),
      options: slots.map((s) => ({ value: s.slot, label: s.name, iconName: "camera" })),
      onChange: (v) => { store.set({ cam: v, camState: null }); if (v > 0) ctx.actions.reloadRules(v); } })) : "");
  }
  const camTimer = setInterval(() => { if (cam() > 0 && !document.hidden) ctx.actions.reloadRules(cam()); }, 5000);
  if (cam() > 0) ctx.actions.reloadRules(cam());
  let last = "";
  function render() {
    renderCams();
    const st = store.get();
    const names = st.state?.faces?.names || {};
    const lastAlert = {};
    for (const a of st.model?.alerts || []) if (!lastAlert[a.rule] || a.t > lastAlert[a.rule]) lastAlert[a.rule] = a.t;
    const other = cam() > 0;
    const loaded = other ? st.camState && st.camState.cam === cam() : st.state != null;
    const watch = (other ? st.camState?.watch : st.state?.watch) || [];
    const following = (other ? st.camState?.following : st.state?.following) || [];
    const key = JSON.stringify([watch, following.map((f) => [f.key, f.status, f.text]), st.levels, lastAlert, names, st.removed, loaded, ready(), st.state?.focus?.suggestion, cam(),
      Math.floor(ctx.nowS() / 60)]);
    if (key === last) return;
    last = key;
    renderSuggestion(st.state?.focus?.suggestion, names);
    renderFollowing(loaded ? following : [], names);
    clear(listBox);
    if (!loaded) {
      listBox.append(ready() ? skeleton({ lines: 3, label: "Loading rules" })
        : emptyState({ iconName: "eye-off", title: "Your watch list shows while watching", text: "Your watch list is kept. Start watching to see and change it.",
          actionLabel: "Start watching", actionIcon: "play", onAction: () => ctx.startDialog() }));
    } else if (!watch.length && !following.length) {
      listBox.append(emptyState({ iconName: "rules", title: "Nothing on your watch list yet", text: "Tell SecondLook what to watch for, in your own words or from a common rule.",
        actionLabel: "New rule", onAction: () => openComposer(ctx) }));
    } else {
      for (const w of watch) {
        const r = ruleView(w, { names, levels: st.levels, lastAlert, now: ctx.nowS() });
        if (r.waiting) r.blockedBy = `Waiting for ${r.who || "the person"} to come back into view.`;
        if (r.pausedUntil) r.snoozedUntil = snoozeText(r.pausedUntil, ctx.nowS());
        listBox.append(ruleCard(r, { now: ctx.nowS(), snooze: true, tiers: TIERS,
          onTier: async (tier) => {
            try { await api.live(`rules/tier?${camQs(cam())}`, { body: { label: r.label, tier } }); ctx.toast("Sensitivity changed.", { tone: "ok" }); }
            catch (e) { ctx.toast(api.explain(e, "Changing the sensitivity")); last = ""; render(); }
          },
          onSnooze: (choice) => ctx.actions.snooze(r.label, choice, cam()),
          onResume: () => ctx.actions.snooze(r.label, "resume", cam()),
          onEdit: () => levelDialog(ctx, r),
          onRemove: () => remove(r) }));
      }
    }
    renderRemoved(st.removed);
  }

  // follow rules ("track this person", a tap): who (a live picture of them), the status, Stop following
  const FOLLOW_STATUS = { following: "Following now", lost: "Lost for a moment: looking for them", waiting: "Out of view: following again when they come back",
    looking: "Not seen yet: following as soon as they appear" };
  function renderFollowing(list, names) {
    clear(followBox);
    if (!list.length) return;
    const id = nextId("fw");
    followBox.setAttribute("aria-labelledby", id);
    followBox.append(h("h2", { id, text: "Following" }), h("div.stack", {}, list.map((f) => {
      const who = !f.label ? "Someone you described" : names[f.label] ? `${names[f.label]} (${f.label})` : f.label;
      const pic = f.status === "following"
        ? h("img.follow-pic", { src: api.liveUrl(`focus/crop.jpg?label=${encodeURIComponent(f.label)}&${camQs(cam())}&v=${Date.now()}`), alt: `${who} now`, loading: "lazy" })
        : h("div.follow-pic.follow-pic--none", {}, icon("person"));
      return h("article.card.follow-card.cluster", {}, pic,
        h("div.grow.stack.stack--tight", {}, h("p.t-strong", { text: who }),
          h("p.t-small", { text: FOLLOW_STATUS[f.status] || f.status }),
          f.text ? h("p.t-small.t-muted", { text: `“${f.text}”` }) : null),
        button({ label: "Stop following", iconName: "x", variant: "secondary", on: async () => {
          try { await api.live(`focus/remove?${camQs(cam())}`, { body: { label: f.key || f.label } }); ctx.toast(`Stopped following ${who}.`, { tone: "ok" }); }
          catch (e) { ctx.toast(api.explain(e, "Stopping")); }
          if (cam() > 0) ctx.actions.reloadRules(cam());
        } }));
    })));
  }
  const followTimer = setInterval(() => {      // the pictures follow the person: a new one every 3 s while shown
    if (document.hidden) return;
    for (const img of followBox.querySelectorAll("img.follow-pic")) img.src = img.src.replace(/v=\d+/, `v=${Date.now()}`);
  }, 3000);

  function setRemoved(list) { prefs.set("removed", list); store.set({ removed: list }); }
  async function remove(r) {
    try { await api.live(`rules/remove?${camQs(cam())}`, { body: { label: r.label } }); }
    catch (e) { ctx.toast(api.explain(e, "Removing the rule")); return; }
    if (cam() > 0) ctx.actions.reloadRules(cam());
    const entry = { label: r.label, scope: r.scope, sentence: r.sentence, at: Date.now(), cam: cam() };
    setRemoved([entry, ...store.get().removed.filter((x) => x.label !== r.label)].slice(0, 20));
    ctx.toast(`Removed: ${r.sentence}`, { undo: () => restore(entry) });
  }
  async function restore(entry) {
    try { await api.live(`instruct?${camQs(entry.cam || 0)}`, { body: { text: reAddText(entry), tz_offset_min: tz() } }); }
    catch (e) { ctx.toast(api.explain(e, "Restoring the rule")); return; }
    setRemoved(store.get().removed.filter((x) => x.label !== entry.label));
    ctx.toast("Restoring the rule. It shows here in a moment.", { tone: "ok" });
  }
  function renderRemoved(list) {
    clear(removedBox);
    if (!list.length) return;
    const id = nextId("rm");
    removedBox.setAttribute("aria-labelledby", id);
    removedBox.append(h("div.cluster.cluster--between", {}, h("h2", { id, text: "Removed rules" }),
      button({ label: "Clear this list", variant: "quiet", on: () => setRemoved([]) })),
    h("div.stack", {}, list.map((x) => ruleCard({ removed: true, sentence: x.sentence }, { onRestore: () => restore(x) }))));
  }

  function renderSuggestion(sg, names) {
    clear(suggestBox);
    if (!sg) return;
    const who = names[sg.person] || sg.person;
    suggestBox.append(h("section.card.suggest.stack.stack--tight", { aria: { label: "A question about a person" } },
      h("p.t-strong.cluster", {}, icon("person"), h("span", { text: `Is this ${who} again?` })),
      h("p.t-small.t-muted", { text: "Someone who looks like them came back into view. A yes keeps their rules on them." }),
      h("div.cluster", {},
        button({ label: "Yes", iconName: "check", variant: "primary", on: () => answer(true) }),
        button({ label: "No", iconName: "x", variant: "secondary", on: () => answer(false) }))));
  }
  async function answer(yes) {
    try { await api.live(`memory/answer?${camQs(cam())}`, { body: { yes } }); clear(suggestBox); }
    catch (e) { ctx.toast(api.explain(e, "Answering")); }
  }

  // ---- routine checks
  async function loadRoutines() {
    clear(routinesBox);
    routinesBox.append(h("h2", { id: ids.routines, text: "Daily checks" }),
      h("p.t-small.t-muted", { text: "A check tells you when something did not happen by a time, like medicine by 9 PM." }));
    const list = h("ul.stack.stack--tight.plain-list");
    routinesBox.append(list);
    let rs = [];
    try { rs = (await api.live("routines")).routines || []; }
    catch (e) { list.append(h("li.t-muted", { text: ready() ? "Daily checks did not load." : "Daily checks show while watching." })); }
    for (const r of rs) {
      const state = r.state === "met" ? ["Done today", "ok", "check"] : r.state === "missed" ? ["Missed today", "urgent", "alert-triangle"] : ["Not yet", "neutral", "clock"];
      list.append(h("li.card.routine", {},
        h("div.grow.stack.stack--tight", {}, h("p.t-strong", { text: cap(r.name || r.what || "Check") }),
          h("p.t-small.t-muted", { text: `${Number.isFinite(r.count) ? `${r.count} of ${r.min_count || 1} today` : ""}` })),
        chip({ text: state[0], tone: state[1], iconName: state[2] }),
        iconButton({ iconName: "trash", label: `Remove the check ${r.name || r.what || ""}`, on: async () => {
          try { await api.live(`routines?id=${encodeURIComponent(r.id)}`, { method: "DELETE" }); loadRoutines(); }
          catch (e) { ctx.toast(api.explain(e, "Removing the check")); }
        } })));
    }
    if (ready()) {
      const f = field({ label: "New check", placeholder: "Remind me if Dad has not taken medicine by 9 PM" });
      const inp = f.querySelector("input");
      routinesBox.append(h("form.stack.stack--tight", { on: { submit: async (e) => {
        e.preventDefault();
        if (!inp.value.trim()) return;
        try { await api.live("routines", { body: { text: inp.value.trim(), tz_offset_min: tz() } }); inp.value = ""; loadRoutines(); }
        catch (err) { ctx.toast(api.explain(err, "Adding the check")); }
      } } }, f, h("div.cluster", {}, button({ label: "Add check", iconName: "plus", variant: "secondary", type: "submit" }))));
    }
  }

  const unsubs = [store.subscribe(render, ["state", "levels", "model", "removed", "status", "slots", "cam", "camState"]),
    store.subscribe((st, ch) => { if (ch.includes("model") && st.model && st.model.routinesTick !== rtTick) { rtTick = st.model.routinesTick; loadRoutines(); } }, ["model"])];
  let rtTick = store.get().model?.routinesTick || 0;
  render();
  loadRoutines();
  if (ctx.route.query.new) openComposer(ctx, { pack: ctx.route.query.pack || "" });
  return () => { unsubs.forEach((u) => u()); clearInterval(camTimer); clearInterval(followTimer); };
}
